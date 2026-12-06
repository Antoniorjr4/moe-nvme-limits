"""Leitura do arquivo do modelo esparso (sem dependencia de PyTorch)."""
import json, struct
import numpy as np
from common import SparseCfg as C, unpack_trits, unpack_idx6

MAGIC = b"LSP1"


def read_file(path):
    buf = open(path, "rb").read()
    assert buf[:4] == MAGIC
    (hl,) = struct.unpack("<I", buf[4:8])
    head = json.loads(buf[8:8 + hl])
    cfg = head["cfg"]
    for kname, v in cfg.items():
        cur = getattr(C, kname)
        assert (list(cur) if isinstance(cur, tuple) else cur) == v, "config do arquivo difere: " + kname
    pos = 8 + hl
    parts = []
    for n in head["sizes"]:
        parts.append(buf[pos:pos + n])
        pos += n
    assert pos == len(buf)
    L, M, K, ds, E, P, V, d, J, nb = C.L, C.M, C.K, C.ds, C.E, C.P, C.V, C.d, C.J, C.nb
    A = {}
    A["Ck"] = unpack_trits(parts[0], L * M * K * ds).reshape(L, M, K, ds)
    A["Cv"] = unpack_trits(parts[1], L * M * K * ds).reshape(L, M, K, ds)
    A["Cin"] = unpack_trits(parts[2], M * K * ds).reshape(M, K, ds)
    A["Cout"] = unpack_trits(parts[3], M * K * ds).reshape(M, K, ds)
    A["key_idx"] = unpack_idx6(parts[4], L * E * P * M).reshape(L, E, P, M)
    A["val_idx"] = unpack_idx6(parts[5], L * E * P * M).reshape(L, E, P, M)
    A["in_idx"] = unpack_idx6(parts[6], V * M).reshape(V, M)
    A["out_idx"] = unpack_idx6(parts[7], V * M).reshape(V, M)
    A["keys"] = np.frombuffer(parts[8], dtype="<u8").reshape(L, E).copy()
    A["bias"] = np.frombuffer(parts[9], dtype="<i2").astype(np.int32)
    A["Rpos"] = np.frombuffer(parts[10], dtype="<u2").astype(np.int64).reshape(L, nb, C.rnz)
    A["Rneg"] = np.frombuffer(parts[11], dtype="<u2").astype(np.int64).reshape(L, nb, C.rnz)
    A["perm"] = np.frombuffer(parts[12], dtype="<u2").astype(np.int64).reshape(L, J, d)
    A["pneg"] = np.unpackbits(np.frombuffer(parts[13], dtype=np.uint8))[: L * J * d].reshape(L, J, d).astype(bool)
    A["mperm"] = np.frombuffer(parts[14], dtype="<u2").astype(np.int64)
    A["mneg"] = np.unpackbits(np.frombuffer(parts[15], dtype=np.uint8))[:d].astype(bool)
    return A
