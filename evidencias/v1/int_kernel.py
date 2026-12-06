"""Nucleo de inferencia SOMENTE COM INTEIROS, em fluxo (um token por passo, estado O(1)).

Le o arquivo exportado e executa o modelo sem PyTorch e sem nenhuma multiplicacao
ou divisao: apenas soma, subtracao, deslocamento, comparacao, XOR, popcount e
consulta a tabela. check_kernel.py verifica isso estaticamente (tokens do fonte)
e verifica que os logits coincidem bit a bit com o forward do PyTorch.

Este arquivo e uma referencia de corretude em NumPy, nao um motor otimizado: a
velocidade medida aqui nao representa uma implementacao SIMD.
"""
import numpy as np
from common import SparseCfg as C, pack_sig, popcount64
from fileformat import read_file


def tdot(v, pos, neg):
    """Produto trit x inteiro sem multiplicar: soma onde +1, subtrai onde -1 (ultimo eixo)."""
    return np.where(pos, v, 0).sum(-1) - np.where(neg, v, 0).sum(-1)


def key_chunks(key):
    key = int(key)
    return [(key >> (c << 3)) & 255 for c in range(C.mih_chunks)]


class AssocMem:
    """Memoria associativa de capacidade fixa. Chave de 64 bits, valor = codigo PQ (M indices).
    backend 'exact' = forca bruta; 'mih' = Multi-Index Hashing (8 pedacos de 8 bits).
    Com measure=True, cada consulta MIH tambem roda a forca bruta NA MESMA TABELA."""

    def __init__(self, backend, measure=False):
        n = C.mem_slots
        self.keys = np.zeros(n, np.uint64)
        self.codes = np.zeros((n, C.M), np.uint8)
        self.util = np.zeros(n, np.int64)
        self.age = np.zeros(n, np.int64)
        self.n = 0
        self.clock = 0
        self.backend = backend
        self.measure = measure
        self.buckets = [dict() for _ in range(C.mih_chunks)]
        self.q = 0
        self.hit = 0
        self.tot = 0
        self.cand = 0
        self.evictions = 0

    def write(self, key, code):
        if self.n < C.mem_slots:
            slot = self.n
            self.n += 1
        else:                                   # despejo: menor utilidade, depois o mais antigo
            slot = int(np.argmin((self.util << 32) | self.age))
            if self.backend == "mih":
                for c, v in enumerate(key_chunks(self.keys[slot])):
                    self.buckets[c][v].discard(slot)
            self.evictions += 1
        self.keys[slot] = key
        self.codes[slot] = code
        self.util[slot] = 0
        self.age[slot] = self.clock
        self.clock += 1
        if self.backend == "mih":
            for c, v in enumerate(key_chunks(key)):
                self.buckets[c].setdefault(v, set()).add(slot)

    def exact(self, key):
        if self.n == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        ham = popcount64(self.keys[:self.n] ^ key).astype(np.int64)
        top = np.sort((ham << 16) | np.arange(self.n))[:C.mem_r]
        return top & 65535, top >> 16

    def mih(self, key):
        cand = set()
        for c, v in enumerate(key_chunks(key)):
            b = self.buckets[c].get(v)
            if b:
                cand |= b
        self.cand += len(cand)
        if not cand:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        ca = np.fromiter(cand, np.int64, len(cand))
        ham = popcount64(self.keys[ca] ^ key).astype(np.int64)
        top = np.sort((ham << 16) | ca)[:C.mem_r]
        return top & 65535, top >> 16

    def query(self, key):
        self.q += 1
        if self.backend == "exact":
            slots, dist = self.exact(key)
        else:
            slots, dist = self.mih(key)
            if self.measure:
                es, ed = self.exact(key)
                if len(ed):
                    self.tot += len(ed)
                    self.hit += min(len(ed), int((dist <= ed[-1]).sum()))
        self.util[slots] += 1
        return slots


class Kernel:
    def __init__(self, path):
        A = read_file(path)
        arM = np.arange(C.M)
        self.Ck_pos, self.Ck_neg = A["Ck"] > 0, A["Ck"] < 0
        self.Cv_pos, self.Cv_neg = A["Cv"] > 0, A["Cv"] < 0
        self.Co_pos, self.Co_neg = A["Cout"] > 0, A["Cout"] < 0
        self.Ck_int = A["Ck"].astype(np.int32)
        self.W_in = A["Cin"][arM[None, :], A["in_idx"]].reshape(C.V, C.d).astype(np.int32) << C.emb_shift
        self.key_idx, self.val_idx, self.out_idx = A["key_idx"], A["val_idx"], A["out_idx"]
        self.keys, self.bias = A["keys"], A["bias"]
        self.Rpos, self.Rneg = A["Rpos"], A["Rneg"]
        self.perm, self.pneg = A["perm"], A["pneg"]
        self.mperm, self.mneg = A["mperm"], A["mneg"]
        self.shifts = np.array(C.ema_shifts, np.int32)[None, :, None]
        self.ids = np.arange(C.E, dtype=np.uint32)
        self.arM = arM
        self.arJ = np.arange(C.J)[:, None]
        self.rankP = (C.P - 1) - np.arange(C.P)
        self.usage = np.zeros((C.L, C.E), np.int64)

    def reset(self, S, backend="exact", measure=False):
        """backend: 'exact', 'mih' ou uma lista com um backend por fluxo."""
        self.S = S
        self.s = np.zeros((C.L, S, C.J, C.d), np.int32)
        backends = [backend for _ in range(S)] if isinstance(backend, str) else list(backend)
        self.mems = [AssocMem(b, measure) for b in backends]
        self.t = 0

    def sig(self, l, z):
        proj = z[:, self.Rpos[l]].sum(-1) - z[:, self.Rneg[l]].sum(-1)
        return pack_sig(proj > 0)

    def step(self, byte):
        """byte: (S,) uint8. Devolve logits inteiros (S,V) para o proximo byte."""
        S, M, K, d = self.S, C.M, C.K, C.d
        arS = np.arange(S)
        x = self.W_in[byte]
        for l in range(C.L):
            s = self.s[l]
            sb = s[:, self.arJ, self.perm[l]]
            sb = np.where(self.pneg[l][None], -sb, sb)
            z0 = x + sb.sum(1)
            self.s[l] = s + ((x[:, None, :] - s) >> self.shifts)
            n1 = np.abs(z0).sum(-1)
            sh = (n1 >= (d << 5)).astype(np.int32) + (n1 >= (d << 6)) + (n1 >= (d << 7))
            z = np.clip(z0 >> sh[:, None], -127, 127)
            if l == C.mem_layer:
                sq = self.sig(l, z)
                m = np.zeros((S, d), np.int32)
                for i in range(S):
                    slots = self.mems[i].query(sq[i])
                    for sl in slots:
                        m[i] += self.Ck_int[l][self.arM, self.mems[i].codes[sl]].reshape(d)
                if (self.t & (C.mem_W - 1)) == C.mem_W - 1:
                    Tq = tdot(z.reshape(S, M, 1, C.ds), self.Ck_pos[l][None], self.Ck_neg[l][None])
                    code = Tq.argmax(-1)
                    for i in range(S):
                        self.mems[i].write(sq[i], code[i])
                mb = (m << C.mem_shift)[:, self.mperm]
                mb = np.where(self.mneg[None], -mb, mb)
                z = np.clip(z + mb, -127, 127)
            # roteamento Hamming: XOR + popcount, empate -> menor id
            sig = self.sig(l, z)
            ham = popcount64(sig[:, None] ^ self.keys[l][None, :]).astype(np.uint32)
            part = np.partition((ham << 12) | self.ids[None, :], C.k - 1, axis=1)[:, :C.k]
            part.sort(axis=1)
            sel = (part & 4095).astype(np.int64)
            np.add.at(self.usage[l], sel.ravel(), 1)
            # LUT e pontuacao das chaves por lookups
            Tz = tdot(z.reshape(S, M, 1, C.ds), self.Ck_pos[l][None], self.Ck_neg[l][None])
            aK = self.key_idx[l][sel]
            sc = Tz[arS[:, None, None, None], self.arM[None, None, None, :], aK].sum(-1)
            comp = (sc << 6) + self.rankP
            fi = np.argpartition(-comp, C.s - 1, axis=-1)[..., :C.s]
            fs = np.take_along_axis(sc, fi, -1)
            q = (fs > 0).astype(np.int32) + (fs >= C.th2) + ((fs >= C.th3).astype(np.int32) << 1)
            # valores: histograma por palavra de codigo e decodificacao por soma/subtracao
            bV = self.val_idx[l][sel[..., None], fi]
            h = np.zeros((S, M, K), np.int32)
            np.add.at(h, (arS[:, None, None, None], self.arM[None, None, None, :], bV), q[..., None])
            hv = h[:, :, :, None]
            y = np.where(self.Cv_pos[l][None], hv, 0).sum(2) - np.where(self.Cv_neg[l][None], hv, 0).sum(2)
            x = np.clip(x + y.reshape(S, d), -127, 127)
        To = tdot(x.reshape(S, M, 1, C.ds), self.Co_pos[None], self.Co_neg[None])
        self.t += 1
        return To[:, self.arM[None, :], self.out_idx].sum(-1) + self.bias[None, :]
