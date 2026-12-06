"""MB5 passo 1: GPTQ (Hadamard + Hessiana por especialista) em 3 e 4 bits, grade simetrica sem zero
{(2k+1)s}, grupos de 64 com escala fp16. Grava por camada, em q3/layer_i.pt:
  codigos empacotados uint8 (k4+8) | (k3+4)<<4, escalas fp16 de cada largura,
  erro absoluto ponderado pela Hessiana por especialista (E[||dW x||^2] por token roteado), gate+up e down somados.
Uso: python quant3.py <camada_ini> <camada_fim>"""
import sys, time, gc, torch
import torch.nn.functional as F
from lib import *
from quant import hadamard, hess, G


def qb_col(w, s, b):
    L = 2 ** (b - 1)
    k = torch.floor(w / s / 2).clamp(-L, L - 1)
    return (k * 2 + 1) * s, k


def best_scale_b(Wg, b):
    m = Wg.abs().amax(-1).clamp(min=1e-8)
    L = 2 ** (b - 1)
    best = bs = None
    for a in torch.linspace(0.4, 1.0, 13):
        s = m * a / (2 * L - 1)
        q = (torch.floor(Wg / s[..., None] / 2).clamp(-L, L - 1) * 2 + 1) * s[..., None]
        err = (q - Wg).pow(2).sum(-1)
        if best is None:
            best, bs = err, s.clone()
        else:
            msk = err < best
            best = torch.where(msk, err, best); bs = torch.where(msk, s, bs)
    return bs


def gptq_b(Wt, H, b, damp=0.01, blk=128):
    E_, R, C = Wt.shape
    Wt = Wt.clone(); H = H.clone()
    Hd = torch.diagonal(H, dim1=1, dim2=2)
    dead = Hd == 0
    Hd[dead] = 1
    Wt[dead[:, None, :].expand_as(Wt)] = 0
    Hd += damp * Hd.mean(-1, keepdim=True)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(Wt); Kc = torch.zeros(E_, R, C, dtype=torch.int8)
    S = torch.zeros(E_, R, C // G)
    for b0 in range(0, C, blk):
        b1 = b0 + blk
        W1 = Wt[:, :, b0:b1].clone(); Er = torch.zeros_like(W1)
        Hi = Hinv[:, b0:b1, b0:b1]
        for j in range(b1 - b0):
            c = b0 + j
            w = W1[:, :, j]
            if c % G == 0:
                S[:, :, c // G] = best_scale_b(torch.cat([W1[:, :, j:], Wt[:, :, b1:]], -1)[:, :, :G], b)
            q, k = qb_col(w, S[:, :, c // G], b)
            Q[:, :, c] = q; Kc[:, :, c] = k.to(torch.int8)
            err = (w - q) / Hi[:, j, j][:, None]
            W1[:, :, j:] -= err[:, :, None] * Hi[:, j, j:][:, None, :]
            Er[:, :, j] = err
        Wt[:, :, b1:] -= Er @ Hinv[:, b0:b1, b1:]
    return Q, Kc, S


def run_layer(i):
    t0 = time.time()
    L = load_layer(i)
    X = torch.load(f"ref/xmoe_cal_{i}.pt")
    rt = torch.load(f"ref/route_{i}.pt")
    idx = rt["idx"].view(-1, K)[:X.shape[0]].long()
    R1, R2 = hadamard(D, 1000 + i), hadamard(FF, 2000 + i)
    Wgu = torch.cat([L["gate"], L["up"]], 1).float()
    Wd = L["down"].float()
    Hgu, n = hess(X, idx, E)
    Hdn = torch.zeros(E, FF, FF)
    for e in range(E):
        rows = (idx == e).any(-1).nonzero(as_tuple=True)[0]
        if len(rows):
            xe = X[rows]
            a = (F.silu(xe @ L["gate"][e].T) * (xe @ L["up"][e].T)).float()
            Hdn[e] = a.T @ a / len(rows)
    del X, L; gc.collect()
    out = {"ntok": n}
    abserr = {3: torch.zeros(E), 4: torch.zeros(E)}
    relnum = {3: torch.zeros(E), 4: torch.zeros(E)}; relden = torch.zeros(E)
    for tag, Wm, Hm, Rm in [("gu", Wgu, Hgu, R1), ("d", Wd, Hdn, R2)]:
        packs, S3s, S4s = [], [], []
        for e0 in range(0, E, 8):
            Wr = Wm[e0:e0 + 8] @ Rm.T
            Hr = Rm @ Hm[e0:e0 + 8] @ Rm.T
            den = torch.einsum("erc,ecd,erd->e", Wr, Hr, Wr)
            relden[e0:e0 + 8] += den
            ks = {}
            for b in (3, 4):
                Q, Kc, S = gptq_b(Wr, Hr, b)
                Dl = Wr - Q
                ae = torch.einsum("erc,ecd,erd->e", Dl, Hr, Dl)
                abserr[b][e0:e0 + 8] += ae; relnum[b][e0:e0 + 8] += ae
                ks[b] = Kc
                (S3s if b == 3 else S4s).append(S.half())
                del Q, Dl
            packs.append(((ks[4].to(torch.int16) + 8) | ((ks[3].to(torch.int16) + 4) << 4)).to(torch.uint8))
            del Wr, Hr
        out[f"pack_{tag}"] = torch.cat(packs)
        out[f"S3_{tag}"] = torch.cat(S3s); out[f"S4_{tag}"] = torch.cat(S4s)
    out["abserr3"], out["abserr4"] = abserr[3], abserr[4]
    out["relerr3"], out["relerr4"] = relnum[3] / relden, relnum[4] / relden
    torch.save(out, f"q3/layer_{i}.pt")
    print(f"camada {i} em {time.time()-t0:.0f}s; erro rel. medio 3b={out['relerr3'].mean():.4f} 4b={out['relerr4'].mean():.4f}",
          flush=True)


def dequant(Q3d, tag, b, i):
    """Pesos no espaco original, bf16, a partir dos codigos."""
    p = Q3d[f"pack_{tag}"].to(torch.int16)
    k = (p & 15) - 8 if b == 4 else (p >> 4) - 4
    S = Q3d[f"S{b}_{tag}"].float().repeat_interleave(G, -1)
    Rm = hadamard(D, 1000 + i) if tag == "gu" else hadamard(FF, 2000 + i)
    out = []
    for e0 in range(0, E, 8):
        out.append((((k[e0:e0 + 8].float() * 2 + 1) * S[e0:e0 + 8]) @ Rm).bfloat16())
    return torch.cat(out)


if __name__ == "__main__":
    os.makedirs("q3", exist_ok=True)
    a, b = int(sys.argv[1]), int(sys.argv[2])
    for i in range(a, b):
        run_layer(i)
