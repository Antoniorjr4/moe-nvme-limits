"""MB4: fator de expansao da uniao de especialistas vs taxa de aceitacao, para M = 1,2,4,6,8.
Alvo: OLMoE (roteamento real gravado no passe de referencia). Rascunho: OLMo-1B-0724 (mesmo tokenizador).
Aceitacao gulosa estimada com teacher forcing: o rascunho acerta a posicao t se seu argmax = argmax do alvo.
Uniao: especialistas unicos das M+1 posicoes verificadas, por camada (roteamento das posicoes reais do texto:
aproximacao, porque rascunhos rejeitados roteariam diferente)."""
import json, torch
from collections import OrderedDict
from transformers import AutoModelForCausalLM
from lib import *

meta = torch.load("ref/meta.pt"); ncal = meta["sizes"][0]
names, sizes = meta["names"][1:], meta["sizes"][1:]
T = 1024
ids = torch.cat([torch.load(f"data/{n}.pt") for n in names])
S = ids.shape[0]

# argmax do alvo
tgt_am = torch.cat([torch.load(f"ref/lp_{n}.pt").argmax(-1) for n in names])       # [S,T]
# argmax do rascunho
dm = AutoModelForCausalLM.from_pretrained("models/olmo1b", dtype=torch.bfloat16)
dr_am = []
with torch.no_grad():
    for s in range(S):
        dr_am.append(dm(ids[s:s + 1]).logits[0].argmax(-1))
dr_am = torch.stack(dr_am)
del dm
agree = (dr_am == tgt_am)                                                           # [S,T]
routes = torch.stack([torch.load(f"ref/route_{i}.pt")["idx"][ncal:].long() for i in range(NL)])  # [NL,S,T,K]
Ms = [0, 1, 2, 4, 6, 8]
out = {}
off = 0
for n, ns in zip(names, sizes):
    ag = agree[off:off + ns]
    R = routes[:, off:off + ns]                                                     # [NL,ns,T,K]
    dom = {"alpha_teacher_forced": ag[:, :-1].float().mean().item()}
    # rho: fracao dos especialistas da posicao t+1 que ja estavam na t
    same = (R[:, :, 1:, :, None] == R[:, :, :-1, None, :]).any(-1).float().mean().item()
    dom["rho_consecutivo"] = same
    dom["rho_independencia"] = K / E
    for M in Ms[1:]:
        tok, uni, cnt = 0.0, 0.0, 0
        for s in range(ns):
            for t in range(0, T - M - 1, 7):
                a = 0
                while a < M and ag[s, t + a]:
                    a += 1
                tok += a + 1
                win = R[:, s, t:t + M + 1, :].reshape(NL, -1)
                uni += sum(len(torch.unique(win[l])) for l in range(NL)) / NL
                cnt += 1
        dom[f"M{M}"] = dict(tokens_por_passe=tok / cnt, uniao_sobre_K=uni / cnt / K,
                            G_uniao_crua=(tok / cnt) / (uni / cnt / K))
    # simulacao com cache LRU por camada (frac do total de especialistas), decodificacao sequencial
    for frac in [0.25, 0.5]:
        cap = int(E * frac)
        base_bytes = None
        for M in Ms:
            misses, produced = 0, 0
            for s in range(ns):
                caches = [OrderedDict() for _ in range(NL)]
                t = 0
                while t < T - M - 1:
                    a = 0
                    while a < M and agree[off + s, t + a]:
                        a += 1
                    for l in range(NL):
                        need = set(R[l, s, t:t + M + 1].reshape(-1).tolist())
                        c = caches[l]
                        for e in need:
                            if e in c:
                                c.move_to_end(e)
                            else:
                                misses += 1
                                c[e] = 1
                                if len(c) > cap:
                                    c.popitem(last=False)
                    produced += a + 1
                    t += a + 1
            mpt = misses / produced
            if M == 0:
                base_bytes = mpt
            dom[f"cache{int(frac*100)}_M{M}"] = dict(faltas_por_token=mpt, G_bytes=base_bytes / mpt)
    out[n] = dom
    print(n, json.dumps(dom), flush=True)
    off += ns
json.dump(out, open("res/mb4.json", "w"), indent=1)
