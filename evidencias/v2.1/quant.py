"""MB1: quantizacao por camada, todos os especialistas em lote.
Variantes geradas por camada (pesos dequantizados no espaco original, bf16):
  rtn4 : INT4 assimetrico, grupos de 64, arredondamento simples (o 'ingenuo')
  q2   : base de 2 bits, planos de sinal {+-1,+-3}*s, Hadamard + GPTQ com Hessiana por especialista
  q4n  : q2 + plano de refinamento de 2 bits (GPTQ sobre o residuo) -> codigo de 4 bits aninhado
  cA,cB: compensador de baixo posto de (W - q2), SVD ponderada por H^(1/2), posto 32 (cortes r=8 e r=32 saem dele)
Uso: python quant.py <camada_inicial> <camada_final>"""
import sys, time, torch
import torch.nn.functional as F
from lib import *

G = 64
torch.manual_seed(0)


def hadamard(n, seed):
    Hm = torch.ones(1, 1)
    while Hm.shape[0] < n:
        Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    return Hm / math.sqrt(n) * s[None, :]          # R ortogonal; x' = R x


def rtn4(W):  # W [..., R, C]
    Wg = W.unflatten(-1, (-1, G))
    lo, hi = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / 15
    q = ((Wg - lo) / sc).round().clamp(0, 15)
    return (q * sc + lo).flatten(-2)


LV2 = torch.tensor([-3., -1., 1., 3.])


def q2_col(w, s):          # w [E,R], s [E,R] -> valor quantizado em {+-1,+-3}*s
    return (torch.floor(w / s / 2).clamp(-2, 1) * 2 + 1) * s   # niveis impares -3,-1,1,3


def ref_col(w, b, s):      # refinamento: b + {+-1,+-3}*s/4
    r = s / 4
    return b + (torch.floor((w - b) / r / 2).clamp(-2, 1) * 2 + 1) * r


def best_scale(Wg):        # Wg [E,R,G] -> s [E,R] minimizando MSE do codigo de 2 bits
    m = Wg.abs().amax(-1).clamp(min=1e-8)
    best, bs = None, None
    for a in torch.linspace(0.3, 1.0, 15):
        s = m * a / 3
        q = (torch.floor(Wg / s[..., None] / 2).clamp(-2, 1) * 2 + 1) * s[..., None]
        err = (q - Wg).pow(2).sum(-1)
        if best is None:
            best, bs = err, s.clone()
        else:
            msk = err < best
            best = torch.where(msk, err, best); bs = torch.where(msk, s, bs)
    return bs


def gptq(Wt, H, mode, base=None, S=None, damp=0.01, blk=128):
    """Wt [E,R,C] float32, H [E,C,C]. mode 'q2' (escala por grupo) ou 'ref' (usa base e S fixos)."""
    E_, R, C = Wt.shape
    Wt = Wt.clone()
    H = H.clone()
    dead = torch.diagonal(H, dim1=1, dim2=2) == 0
    Hd = torch.diagonal(H, dim1=1, dim2=2)
    Hd[dead] = 1
    Wt[dead[:, None, :].expand_as(Wt)] = 0
    Hd += damp * Hd.mean(-1, keepdim=True)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(Wt)
    Sout = torch.zeros(E_, R, C // G) if mode == "q2" else S
    for b0 in range(0, C, blk):
        b1 = b0 + blk
        W1 = Wt[:, :, b0:b1].clone(); Q1 = torch.zeros_like(W1); Er = torch.zeros_like(W1)
        Hi = Hinv[:, b0:b1, b0:b1]
        for j in range(b1 - b0):
            c = b0 + j
            w = W1[:, :, j]
            if mode == "q2":
                if c % G == 0:
                    Sout[:, :, c // G] = best_scale(torch.cat([W1[:, :, j:], Wt[:, :, b1:]], -1)[:, :, :G])
                q = q2_col(w, Sout[:, :, c // G])
            else:
                q = ref_col(w, base[:, :, c], S[:, :, c // G])
            Q1[:, :, j] = q
            d = Hi[:, j, j][:, None]
            err = (w - q) / d
            W1[:, :, j:] -= err[:, :, None] * Hi[:, j, j:][:, None, :]
            Er[:, :, j] = err
        Q[:, :, b0:b1] = Q1
        Wt[:, :, b1:] -= Er @ Hinv[:, b0:b1, b1:]
    return Q, Sout


def comp(Eerr, H, r):
    """Fatores A[E,R,r], B[E,r,C] de Eerr ~ A B, minimizando ||(Eerr - AB) H^(1/2)||"""
    ev, V = torch.linalg.eigh(H + 1e-2 * torch.diagonal(H, dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(H.shape[-1]))
    ev = ev.clamp(min=1e-8)
    Hs = V @ torch.diag_embed(ev.sqrt()) @ V.transpose(1, 2)
    Hsi = V @ torch.diag_embed(ev.rsqrt()) @ V.transpose(1, 2)
    U, Sv, Vh = torch.linalg.svd(Eerr @ Hs, full_matrices=False)
    A = U[:, :, :r] * Sv[:, None, :r]
    B = Vh[:, :r, :] @ Hsi
    return A, B


def hess(X, idx, e_count):
    """H por especialista a partir das entradas roteadas. X [N,C], idx [N,K]"""
    C = X.shape[1]
    H = torch.zeros(e_count, C, C)
    n = torch.zeros(e_count)
    for e in range(e_count):
        rows = (idx == e).any(-1).nonzero(as_tuple=True)[0]
        if len(rows):
            xe = X[rows].float()
            H[e] = xe.T @ xe
            n[e] = len(rows)
    return H / n.clamp(min=1)[:, None, None], n


def run_layer(i, save=False):
    t0 = time.time()
    L = load_layer(i)
    X = torch.load(f"ref/xmoe_cal_{i}.pt")                       # [N,D] bf16
    rt = torch.load(f"ref/route_{i}.pt")
    ncal = X.shape[0]
    idx = rt["idx"].view(-1, K)[:ncal].long()
    R1, R2 = hadamard(D, 1000 + i), hadamard(FF, 2000 + i)
    out = {}
    # gate+up empilhados [E, 2FF, D]
    Wgu = torch.cat([L["gate"], L["up"]], 1).float()
    Wd = L["down"].float()                                       # [E, D, FF]
    for tag, Wm in [("gu", Wgu), ("d", Wd)]:
        out[f"rtn4_{tag}"] = torch.cat([rtn4(Wm[e0:e0 + 8]).bfloat16() for e0 in range(0, E, 8)])
        hst = torch.zeros(16)
        for e0 in range(0, E, 8):
            Wg_ = Wm[e0:e0 + 8].unflatten(-1, (-1, G)); lo, hi = Wg_.amin(-1, keepdim=True), Wg_.amax(-1, keepdim=True)
            cq = ((Wg_ - lo) / ((hi - lo).clamp(min=1e-8) / 15)).round().clamp(0, 15)
            hst += torch.histc(cq, 16, -0.5, 15.5)
        out[f"histrtn4_{tag}"] = hst
    Hgu, n = hess(X, idx, E)
    import gc
    # entradas do down = ativacoes intermediarias do modelo BF16
    Hd = torch.zeros(E, FF, FF)
    for e in range(E):
        rows = (idx == e).any(-1).nonzero(as_tuple=True)[0]
        if len(rows):
            xe = X[rows]
            a = (F.silu(xe @ L["gate"][e].T) * (xe @ L["up"][e].T)).float()
            Hd[e] = a.T @ a / len(rows)
    CH = 8
    for tag, Wm, Hm, Rm in [("gu", Wgu, Hgu, R1), ("d", Wd, Hd, R2)]:
        parts = {k: [] for k in ["q2", "q4n", "cA", "cB", "e_q2", "e_q4n"]}
        hist2 = torch.zeros(4); hist4 = torch.zeros(16)
        for e0 in range(0, E, CH):
            Wr = Wm[e0:e0 + CH] @ Rm.T                           # espaco rodado
            Hr = Rm @ Hm[e0:e0 + CH] @ Rm.T
            q2, S = gptq(Wr, Hr, "q2")
            q4, _ = gptq(Wr, Hr, "ref", base=q2, S=S)
            A, B = comp(Wr - q2, Hr, 32)
            parts["q2"].append((q2 @ Rm).bfloat16()); parts["q4n"].append((q4 @ Rm).bfloat16())
            parts["cA"].append(A.bfloat16()); parts["cB"].append((B @ Rm).bfloat16())
            Sx = S.repeat_interleave(G, -1)
            l2 = ((q2 / Sx + 3) / 2).round().clamp(0, 3)
            hist2 += torch.histc(l2, 4, -0.5, 3.5)
            l4 = ((q4 / Sx * 4 + 15) / 2).round().clamp(0, 15)
            hist4 += torch.histc(l4, 16, -0.5, 15.5)
            for nm, Q in [("q2", q2), ("q4n", q4)]:
                D_ = Wr - Q
                parts["e_" + nm].append(torch.einsum("erc,ecd,erd->e", D_, Hr, D_) /
                                        torch.einsum("erc,ecd,erd->e", Wr, Hr, Wr).clamp(min=1e-12))
            del Wr, Hr, q2, q4, A, B
        for k in ["q2", "q4n", "cA", "cB"]:
            out[f"{k}_{tag}"] = torch.cat(parts[k])
        out[f"hist2_{tag}"] = hist2; out[f"hist4n_{tag}"] = hist4
        out[f"relerr_q2_{tag}"] = torch.cat(parts["e_q2"]); out[f"relerr_q4n_{tag}"] = torch.cat(parts["e_q4n"])
    out["ntok"] = n
    if save:
        torch.save(out, f"q/layer_{i}.pt")
    print(f"camada {i} quantizada em {time.time()-t0:.0f}s; erro rel. q2 gu={out['relerr_q2_gu'].mean():.4f} "
          f"q4n gu={out['relerr_q4n_gu'].mean():.4f}; esp. com <64 tokens: {(n<64).sum().item()}", flush=True)
    return out


if __name__ == "__main__":
    os.makedirs("q", exist_ok=True)
    a, b = int(sys.argv[1]), int(sys.argv[2])
    for i in range(a, b):
        run_layer(i)
