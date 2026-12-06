"""Partes comuns: configuracao, dataset real (WikiText-2, nivel de byte), lotes
identicos para as 3 execucoes, empacotamento de bits e medicoes."""
import os, sys, json, time, hashlib, resource, urllib.request
import numpy as np

SEED = 20261203
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "out")
URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/%s.txt"
SHA256 = {  # fixadas para garantir que todos rodem sobre exatamente os mesmos bytes
    "train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
    "valid": "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8",
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
}

# ---------------------------------------------------------------- protocolo
T = 256            # janela de contexto (igual para as 3 execucoes)
BATCH = 8          # janelas por passo -> 2048 tokens por passo
DISK_TARGET = 10_700_000   # bytes


class SparseCfg:
    """Escala 1/1000 da arquitetura dos Blocos 1-3."""
    V = 256          # vocabulario = bytes
    d = 512          # largura do estado (int8)
    ds = 64          # trits por sub-vetor
    M = 8            # sub-espacos por vetor (d = M*ds)
    K = 64           # palavras por codebook (indice de 6 bits) -> 48 bits / 512 pesos = 0,094 bit/peso
    L = 4            # camadas
    E = 3400         # especialistas por camada
    P = 64           # pares chave->valor por especialista
    k = 8            # especialistas ativos por camada (8/3400 = 0,235%)
    s = 4            # chaves que disparam por especialista
    nb = 64          # bits da assinatura / chave do roteador
    rnz = 8          # indices +1 e indices -1 por linha da projecao R
    J = 4            # integradores por camada
    ema_shifts = (0, 1, 2, 4)
    emb_shift = 5    # x0 = trit << 5
    th2 = 512        # limiares da ativacao {1,2,4}
    th3 = 1024
    logit_shift = 10 # p = softmax(logit_inteiro / 2^10)
    mem_layer = 2    # camada que consulta a memoria associativa
    mem_W = 16       # uma escrita a cada 16 tokens
    mem_r = 4        # valores recuperados
    mem_shift = 3    # valor recuperado << 3
    mem_slots = 4096 # 2^22 / 1000 ~ 2^12
    mih_chunks = 8   # 8 pedacos de 8 bits

    @classmethod
    def to_dict(cls):
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cls).items()
                if not k.startswith("_") and not callable(v) and not isinstance(v, classmethod)}


class DenseCfg:
    V = 256
    d = 268
    heads = 4
    L = 6


# ---------------------------------------------------------------- perfil reduzido (teste de saturacao)
# SUBV_CFG=small: mesma arquitetura e mesma densidade (~0,1 bit/peso), ~24x menos disco, para que os
# 10,8 MB de treino superem em muito a capacidade dos dois modelos em poucas epocas de CPU.
PROFILE = os.environ.get("SUBV_CFG", "proto")
if PROFILE == "small":
    BATCH = 32
    OUT_DIR = os.path.join(ROOT, "out_small")
    for _k, _v in dict(d=256, M=4, L=2, E=1086, P=32, k=4, s=4, th2=384, th3=768, mem_layer=1, mem_slots=1024).items():
        setattr(SparseCfg, _k, _v)
    DenseCfg.d, DenseCfg.heads, DenseCfg.L = 64, 4, 4
CURVE_POINTS = 16          # pontos da curva de validacao (mesmos tokens para todas as execucoes)
CURVE_WINDOWS = 128        # janelas de validacao por ponto


# ---------------------------------------------------------------- dataset
def _sha(b):
    return hashlib.sha256(b).hexdigest()


def load_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    out = {}
    for split in ("train", "valid", "test"):
        p = os.path.join(DATA_DIR, split + ".txt")
        if not os.path.exists(p):
            print("baixando", URL % split, flush=True)
            urllib.request.urlretrieve(URL % split, p)
        raw = open(p, "rb").read()
        h = _sha(raw)
        if h != SHA256[split]:
            raise SystemExit("SHA-256 de %s nao confere: %s" % (split, h))
        out[split] = np.frombuffer(raw, dtype=np.uint8)
    return out


def train_batches(train, n_tokens, seed=SEED):
    """Sequencia deterministica de lotes. As 3 execucoes consomem exatamente os mesmos
    lotes, na mesma ordem. Cada lote: (BATCH, T+1) bytes."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n_steps = n_tokens // (BATCH * T)
    starts = rng.integers(0, len(train) - T - 1, size=(n_steps, BATCH))
    idx = starts[:, :, None] + np.arange(T + 1)[None, None, :]
    return train[idx]          # (n_steps, BATCH, T+1) uint8


def eval_windows(arr, max_windows=None):
    """Janelas contiguas, sem sobreposicao: (n, T+1)."""
    n = (len(arr) - 1) // T
    if max_windows:
        n = min(n, max_windows)
    idx = (np.arange(n) * T)[:, None] + np.arange(T + 1)[None, :]
    return arr[idx]


# ---------------------------------------------------------------- bits
def pack_trits(t):
    """t: int8 em {-1,0,1}. 5 trits por byte (3^5 = 243)."""
    t = (np.asarray(t, dtype=np.int16).ravel() + 1).astype(np.uint8)
    pad = (-len(t)) % 5
    t = np.concatenate([t, np.ones(pad, np.uint8)]).reshape(-1, 5)
    w = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    return (t.astype(np.uint16) * w).sum(1).astype(np.uint8).tobytes()


def unpack_trits(buf, n):
    b = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
    out = np.empty((len(b), 5), np.int8)
    for i in range(5):
        out[:, i] = (b % 3) - 1
        b = b // 3
    return out.ravel()[:n]


def pack_idx6(a):
    """a: uint8 < 64. 6 bits por indice."""
    a = np.asarray(a, dtype=np.uint8).ravel()
    bits = np.unpackbits(a[:, None], axis=1, bitorder="little")[:, :6]
    return np.packbits(bits.ravel(), bitorder="little").tobytes()


def unpack_idx6(buf, n):
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")[: n * 6].reshape(n, 6)
    full = np.zeros((n, 8), np.uint8)
    full[:, :6] = bits
    return np.packbits(full, axis=1, bitorder="little").ravel()


def pack_sig(bits):
    """bits: (..., 64) bool -> (...,) uint64 (bit i = posicao i, little-endian)."""
    b = np.ascontiguousarray(np.packbits(bits, axis=-1, bitorder="little"))
    return b.view(np.uint64)[..., 0]


def popcount64(x):
    return np.bitwise_count(x)


# ---------------------------------------------------------------- medicoes
def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def entropy_bits(counts):
    c = np.asarray(counts, dtype=np.float64)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    p = c[c > 0] / tot
    return float(-(p * np.log2(p)).sum())


class Log:
    def __init__(self, name):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.f = open(os.path.join(OUT_DIR, name + ".log"), "w")
        self.t0 = time.time()

    def __call__(self, *a):
        s = "[%7.1fs] " % (time.time() - self.t0) + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def save_json(name, obj):
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)
