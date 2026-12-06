"""Arquitetura esparsa (Blocos 1-3, escala 1/1000) em PyTorch.

O MESMO forward e usado pelo Experimento A (com autograd/STE) e pelo Experimento B
(sem gradiente). Todos os valores que circulam sao inteiros exatos guardados em
float32 (|v| < 2^24), de modo que o nucleo inteiro (int_kernel.py) reproduz os
logits bit a bit a partir do arquivo exportado.

Onde ha produto no forward: somente trit x inteiro na construcao das tabelas
(K*d = 32.768 por camada e por token, independente do numero de especialistas)
e na decodificacao do histograma de valores. O acesso aos pesos virtuais e por
LUT (torch.gather) e o roteamento e XOR + popcount sobre uint64.
"""
import json, struct
import numpy as np
import torch
from torch.autograd import Function
from common import SparseCfg as C, pack_trits, unpack_trits, pack_idx6, unpack_idx6, pack_sig, popcount64

from fileformat import MAGIC, read_file


# ------------------------------------------------------------------ STEs
class FloorSTE(Function):
    @staticmethod
    def forward(ctx, a):
        return torch.floor(a)

    @staticmethod
    def backward(ctx, g):
        return g


class RoundSTE(Function):
    @staticmethod
    def forward(ctx, a):
        return torch.round(a)

    @staticmethod
    def backward(ctx, g):
        return g


class ClipSTE(Function):          # saturacao int8; gradiente passa direto
    @staticmethod
    def forward(ctx, a):
        return a.clamp(-127.0, 127.0)

    @staticmethod
    def backward(ctx, g):
        return g


class TernSTE(Function):          # latente -> {-1,0,+1}; limiar 0,7*media|w| por sub-espaco
    @staticmethod
    def forward(ctx, w):
        thr = 0.7 * w.abs().mean(dim=(-1, -2), keepdim=True)
        return torch.sign(w) * (w.abs() > thr).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        return g


class QSTE(Function):             # ativacao {0,1,2,4}; gradiente como rampa score/th2
    @staticmethod
    def forward(ctx, fs):
        ctx.save_for_backward(fs)
        return (fs > 0).float() + (fs >= C.th2).float() + 2.0 * (fs >= C.th3).float()

    @staticmethod
    def backward(ctx, g):
        (fs,) = ctx.saved_tensors
        return g * ((fs > 0) & (fs < 4 * C.th2)).float() / C.th2


class GateSTE(Function):          # porta do roteador: vale 1 no forward; gradiente como se fosse s
    @staticmethod
    def forward(ctx, ye, s):
        ctx.save_for_backward(ye)
        return ye.clone()

    @staticmethod
    def backward(ctx, g):
        (ye,) = ctx.saved_tensors
        return g, (g * ye).sum(-1)


def tern_np(w):
    """Mesma ternarizacao de TernSTE, em tensor sem gradiente -> float {-1,0,1}."""
    thr = 0.7 * w.abs().mean(dim=(-1, -2), keepdim=True)
    return torch.sign(w) * (w.abs() > thr).to(w.dtype)


# ------------------------------------------------------------------ roteamento Hamming
def route(sig, keys, k, chunk=1024):
    """sig: (N,) uint64, keys: (E,) uint64. Retorna (N,k) int64 com os k especialistas de
    menor distancia de Hamming (XOR + popcount); empate -> menor id."""
    N = sig.shape[0]
    out = np.empty((N, k), np.int64)
    ids = np.arange(keys.shape[0], dtype=np.uint32)
    for a in range(0, N, chunk):
        ham = popcount64(sig[a:a + chunk, None] ^ keys[None, :]).astype(np.uint32)
        comp = (ham << 12) | ids[None, :]
        part = np.partition(comp, k - 1, axis=1)[:, :k]
        part.sort(axis=1)
        out[a:a + chunk] = (part & 4095).astype(np.int64)
    return out


# ------------------------------------------------------------------ modelo
class SparseModel(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        P = torch.nn.Parameter
        # codebooks latentes (ternarizados no forward)
        self.Ck = P(torch.randn(C.L, C.M, C.K, C.ds, generator=g))
        self.Cv = P(torch.randn(C.L, C.M, C.K, C.ds, generator=g))
        self.Cin = P(torch.randn(C.M, C.K, C.ds, generator=g))
        self.Cout = P(torch.randn(C.M, C.K, C.ds, generator=g))
        self.kappa = P(torch.randn(C.L, C.E, C.nb, generator=g) * 0.5)   # chaves latentes do roteador
        self.bias = P(torch.zeros(C.V))                                  # em nats; exportado como int16 (x256)
        # indices de 6 bits (os "pesos" de verdade)
        self.key_idx = torch.from_numpy(rng.integers(0, C.K, (C.L, C.E, C.P, C.M), dtype=np.uint8))
        self.val_idx = torch.from_numpy(rng.integers(0, C.K, (C.L, C.E, C.P, C.M), dtype=np.uint8))
        self.in_idx = torch.from_numpy(rng.integers(0, C.K, (C.V, C.M), dtype=np.uint8))
        self.out_idx = torch.from_numpy(rng.integers(0, C.K, (C.V, C.M), dtype=np.uint8))
        # estruturas fixas (vao para o arquivo)
        rp = np.stack([np.stack([rng.permutation(C.d)[:2 * C.rnz] for _ in range(C.nb)]) for _ in range(C.L)])
        self.Rpos = torch.from_numpy(rp[:, :, :C.rnz].astype(np.int64))
        self.Rneg = torch.from_numpy(rp[:, :, C.rnz:].astype(np.int64))
        self.perm = torch.from_numpy(np.stack([np.stack([rng.permutation(C.d) for _ in range(C.J)])
                                               for _ in range(C.L)]).astype(np.int64))
        self.pneg = torch.from_numpy(rng.integers(0, 2, (C.L, C.J, C.d)).astype(bool))
        self.mperm = torch.from_numpy(rng.permutation(C.d).astype(np.int64))
        self.mneg = torch.from_numpy(rng.integers(0, 2, (C.d,)).astype(bool))
        self.offs = (torch.arange(C.M) * C.K)                       # deslocamento do sub-espaco na LUT achatada
        self.div = torch.tensor([float(1 << s) for s in C.ema_shifts]).view(1, C.J, 1)
        self.keys_np = None
        self.refresh_keys()

    # -- chaves binarias do roteador
    def refresh_keys(self):
        self.keys_np = pack_sig((self.kappa.detach() > 0).numpy())      # (L,E) uint64

    def tern(self, w):
        return TernSTE.apply(w)

    def signature(self, l, z):
        """z: (N,d) inteiro. sigma = [soma(z[Rpos]) - soma(z[Rneg]) > 0] -> bits (N,nb) bool."""
        zd = z.detach()
        proj = zd[:, self.Rpos[l]].sum(-1) - zd[:, self.Rneg[l]].sum(-1)
        return (proj > 0)

    def table(self, z, Cb):
        """LUT: T[n,j,k] = <Cb[j,k,:], z_j>  (trit x inteiro)."""
        return torch.einsum("nmd,mkd->nmk", z.reshape(-1, C.M, C.ds), Cb)

    # -- forward
    def forward(self, tok, collect=False, start=0, x_in=None, keep_x=False):
        """start/x_in: recomeca a partir da entrada (ja calculada) da camada `start` -- usado pelo
        sono do Experimento B para nao recalcular camadas que nao mudaram."""
        B, T = tok.shape
        N = B * T
        d, M, K = C.d, C.M, C.K
        info = {"layers": [], "xs": []}
        ar = torch.arange(M)
        if start == 0:
            Cin = self.tern(self.Cin)
            x = Cin[ar, self.in_idx[tok].long()].reshape(B, T, d) * float(1 << C.emb_shift)
            if collect:
                x.retain_grad() if x.requires_grad else None
                info["x0"] = x
        else:
            x = x_in
        for l in range(start, C.L):
            if keep_x:
                info["xs"].append(x)
            Ck = self.tern(self.Ck[l])
            Cv = self.tern(self.Cv[l])
            # --- integradores (estado O(1) por camada); contexto usa o estado ANTES do token atual
            s = x.new_zeros(B, C.J, d)
            prev = []
            for t in range(T):
                prev.append(s)
                s = s + FloorSTE.apply((x[:, t, None, :] - s) / self.div)
            S = torch.stack(prev, 1)                                   # (B,T,J,d)
            Sb = torch.gather(S, 3, self.perm[l].view(1, 1, C.J, d).expand(B, T, C.J, d))
            Sb = torch.where(self.pneg[l].view(1, 1, C.J, d), -Sb, Sb)
            z0 = x + Sb.sum(2)
            # --- normalizacao por potencia de dois + saturacao
            n1 = z0.detach().abs().sum(-1, keepdim=True)
            dv = 1.0 + (n1 >= 32 * d).float() + 2.0 * (n1 >= 64 * d).float() + 4.0 * (n1 >= 128 * d).float()
            z = ClipSTE.apply(FloorSTE.apply(z0 / dv))
            # --- memoria associativa (janela local, busca exata; ver README)
            if l == C.mem_layer:
                zq = z.reshape(N, d)
                sq = pack_sig(self.signature(l, zq).numpy()).reshape(B, T)
                wpos = np.arange(C.mem_W - 1, T, C.mem_W)
                nw = len(wpos)
                if nw > 0:
                    with torch.no_grad():
                        Tq = self.table(z[:, wpos].reshape(-1, d), Ck.detach())
                        codes = Tq.argmax(-1).view(B, nw, M)           # valor = codigo PQ de z
                    ham = popcount64(sq[:, :, None] ^ sq[:, None, wpos]).astype(np.int64)
                    comp = (ham << 8) | np.arange(nw)[None, None, :]
                    valid = wpos[None, None, :] < np.arange(T)[None, :, None]
                    comp = np.where(valid, comp, 1 << 40)
                    r = min(C.mem_r, nw)
                    part = np.sort(comp, axis=2)[:, :, :r]
                    ok = torch.from_numpy(part < (1 << 40))
                    slot = torch.from_numpy(part & 255)
                    vals = Ck[ar, codes].reshape(B, nw, d)             # decodifica (trits)
                    got = vals[torch.arange(B).view(B, 1, 1), slot]    # (B,T,r,d)
                    m = (got * ok.unsqueeze(-1).float()).sum(2) * float(1 << C.mem_shift)
                    mb = m[:, :, self.mperm]
                    mb = torch.where(self.mneg.view(1, 1, d), -mb, mb)
                    z = ClipSTE.apply(z + mb)
            zf = z.reshape(N, d)
            # --- assinatura e roteamento Hamming (XOR + popcount)
            bits = self.signature(l, zf)
            sig = pack_sig(bits.numpy())
            sel_np = route(sig, self.keys_np[l], C.k)
            sel = torch.from_numpy(sel_np)                             # (N,k)
            # --- LUT das chaves e pontuacao por lookups
            Tz = self.table(zf, Ck)                                    # (N,M,K)
            aK = self.key_idx[l][sel].long() + self.offs               # (N,k,P,M)
            sc = torch.gather(Tz.reshape(N, M * K), 1, aK.view(N, -1)).view(N, C.k, C.P, M).sum(-1)
            del aK
            comp = sc.detach() * C.P + (C.P - 1 - torch.arange(C.P)).float()
            fi = comp.topk(C.s, dim=-1).indices                        # (N,k,s) linhas que disparam
            fs = sc.gather(-1, fi)
            if collect and fs.requires_grad:
                fs.retain_grad()
            q = QSTE.apply(fs)                                         # {0,1,2,4}
            # --- valores: histograma por palavra de codigo, depois decodificacao trit x inteiro
            bV = self.val_idx[l][sel.unsqueeze(-1), fi].long() + self.offs      # (N,k,s,M)
            h = x.new_zeros(N, C.k, M * K).scatter_add(
                2, bV.view(N, C.k, C.s * M), q.unsqueeze(-1).expand(N, C.k, C.s, M).reshape(N, C.k, C.s * M))
            ye = torch.einsum("nkmc,mcd->nkmd", h.view(N, C.k, M, K), Cv).reshape(N, C.k, d)
            if collect and ye.requires_grad:
                ye.retain_grad()
            sgn = bits.float() * 2 - 1
            st = (torch.tanh(self.kappa[l][sel]) * sgn.unsqueeze(1)).mean(-1)   # (N,k)
            y = GateSTE.apply(ye, st).sum(1)
            x = ClipSTE.apply(x + y.view(B, T, d))
            if collect:
                info["layers"].append(dict(z=zf.detach(), sel=sel, fi=fi, fs=fs, q=q.detach(), ye=ye,
                                           h=h.detach(), Tz=Tz.detach(), sig=sig))
        if keep_x:
            info["xs"].append(x)                       # xs[L] = estado final
        xl = x.reshape(N, d)
        To = self.table(xl, self.tern(self.Cout))
        oi = (self.out_idx.long() + self.offs).view(-1)
        bias_i = RoundSTE.apply(self.bias * float(1 << C.logit_shift))
        logits = To.reshape(N, M * K)[:, oi].view(N, C.V, M).sum(-1) + bias_i
        if collect:
            if logits.requires_grad:
                logits.retain_grad()
            info["xl"] = xl.detach()
            info["To"] = To.detach()
        return logits, info          # logits inteiros; p = softmax(logits / 2^logit_shift)

    # ------------------------------------------------------------------ arquivo
    def export(self, path):
        with torch.no_grad():
            blobs = []
            for w in (self.Ck, self.Cv, self.Cin, self.Cout):
                blobs.append(pack_trits(tern_np(w.detach()).numpy().astype(np.int8)))
            for a in (self.key_idx, self.val_idx, self.in_idx, self.out_idx):
                blobs.append(pack_idx6(a.numpy()))
            self.refresh_keys()
            blobs.append(self.keys_np.astype("<u8").tobytes())
            blobs.append(torch.round(self.bias.detach() * (1 << C.logit_shift)).clamp(-32768, 32767)
                         .numpy().astype("<i2").tobytes())
            blobs.append(self.Rpos.numpy().astype("<u2").tobytes())
            blobs.append(self.Rneg.numpy().astype("<u2").tobytes())
            blobs.append(self.perm.numpy().astype("<u2").tobytes())
            blobs.append(np.packbits(self.pneg.numpy()).tobytes())
            blobs.append(self.mperm.numpy().astype("<u2").tobytes())
            blobs.append(np.packbits(self.mneg.numpy()).tobytes())
        head = json.dumps({"cfg": C.to_dict(), "sizes": [len(b) for b in blobs]}).encode()
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack("<I", len(head)) + head)
            for b in blobs:
                f.write(b)

    def load_file(self, path):
        """Recarrega os parametros discretos a partir do arquivo (para avaliar exatamente
        o que esta em disco)."""
        A = read_file(path)
        with torch.no_grad():
            for name in ("Ck", "Cv", "Cin", "Cout"):
                getattr(self, name).copy_(torch.from_numpy(A[name].astype(np.float32)))  # trits: ternarizacao e idempotente
            self.key_idx = torch.from_numpy(A["key_idx"].copy())
            self.val_idx = torch.from_numpy(A["val_idx"].copy())
            self.in_idx = torch.from_numpy(A["in_idx"].copy())
            self.out_idx = torch.from_numpy(A["out_idx"].copy())
            bits = np.unpackbits(A["keys"].view(np.uint8).reshape(C.L, C.E, 8), axis=-1, bitorder="little")
            self.kappa.copy_(torch.from_numpy(bits.astype(np.float32) * 2 - 1))
            self.bias.copy_(torch.from_numpy(A["bias"].astype(np.float32)) / (1 << C.logit_shift))
            self.Rpos, self.Rneg = torch.from_numpy(A["Rpos"]), torch.from_numpy(A["Rneg"])
            self.perm, self.pneg = torch.from_numpy(A["perm"]), torch.from_numpy(A["pneg"])
            self.mperm, self.mneg = torch.from_numpy(A["mperm"].copy()), torch.from_numpy(A["mneg"])
            self.refresh_keys()
            assert (self.keys_np == A["keys"]).all()


def virtual_weights():
    return C.L * C.E * C.P * 2 * C.d + 2 * C.V * C.d
