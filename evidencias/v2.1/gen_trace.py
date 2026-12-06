"""Gera o rastro real de faltas para o MB2 (replay no NVMe do PC).
Decodificacao sequencial sobre texto real (100 tokens de cada dominio), cache LRU por camada.
Saida: pc/trace_c{25,50}{,_ref}.bin  (int32 n; n x {int32 tok, int16 camada, int16 esp, int32 bytes})"""
import struct, torch
from collections import OrderedDict
from lib import NL, E, K

BASE, REF = 1769472, 1572864
meta = torch.load("ref/meta.pt"); ncal = meta["sizes"][0]; sizes = meta["sizes"][1:]
R = torch.stack([torch.load(f"ref/route_{i}.pt")["idx"][ncal:].long() for i in range(NL)])  # [NL,S,T,K]
seqs = [0, sizes[0], sizes[0] + sizes[1]]   # primeira sequencia de cada dominio
for frac in [0.25, 0.5]:
    for ref in [False, True]:
        cap = int(E * frac); caches = [OrderedDict() for _ in range(NL)]
        recs = []; tok = 0; hits = misses = 0
        for s in seqs:
            for t in range(100):
                for l in range(NL):
                    c = caches[l]
                    for slot, e in enumerate(R[l, s, t].tolist()):
                        if e in c:
                            c.move_to_end(e); hits += 1
                        else:
                            misses += 1
                            c[e] = 1
                            if len(c) > cap:
                                c.popitem(last=False)
                            recs.append((tok, l, e, BASE + (REF if (ref and slot == 0) else 0)))
                tok += 1
        fn = f"pc/trace_c{int(frac*100)}{'_ref' if ref else ''}.bin"
        with open(fn, "wb") as f:
            f.write(struct.pack("<i", len(recs)))
            for r in recs:
                f.write(struct.pack("<ihhi", *r))
        print(fn, "acerto", round(hits / (hits + misses), 3), "leituras", len(recs),
              "GB", round(sum(r[3] for r in recs) / 1e9, 2))
