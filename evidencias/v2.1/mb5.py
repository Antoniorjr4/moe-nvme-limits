"""MB5 passo 2: aloca 4 bits por especialista (o resto em 3 bits) e mede KL e trafego de SSD.
Estatisticas de alocacao vem SO dos tokens de calibracao (p_e, E[w^2|e], acerto do cache h_e).
Avaliacao nos conjuntos separados (wiki, codigo, pt), com o mesmo orcamento de trafego para os dois criterios:
  Imp : escolhe por ganho de qualidade dImp_e = p_e * E[w^2|e] * (err3_e - err4_e)
  Traf: escolhe por dImp_e / t_e, com t_e = p_e * (1 - h_e) = faltas esperadas por token (a ideia nova)."""
import json, time, gc, torch
import torch.nn.functional as F
from collections import OrderedDict
from lib import *
from quant import rtn4
from quant3 import dequant

meta = torch.load("ref/meta.pt"); names, sizes = meta["names"], meta["sizes"]
ncal = sizes[0]; ev_names = names[1:]; T = 1024
ids = torch.cat([torch.load(f"data/{n}.pt") for n in ev_names]); S = ids.shape[0]
PAR = 3 * D * FF
CAP = int(E * 0.25)


def lru_hits(routes):          # routes [Nseq,T,K] long -> hits[E], acc[E]
    hits = torch.zeros(E); acc = torch.zeros(E); c = OrderedDict()
    for e_list in routes.view(-1, K).tolist():
        for e in e_list:
            acc[e] += 1
            if e in c:
                hits[e] += 1; c.move_to_end(e)
            else:
                c[e] = 1
                if len(c) > CAP:
                    c.popitem(last=False)
    return hits, acc


# ---------- estatisticas de calibracao e alocacao ----------
stats = []
for i in range(NL):
    rt = torch.load(f"ref/route_{i}.pt")
    idx = rt["idx"][:ncal].long(); w = rt["w"][:ncal].float()
    q = torch.load(f"q3/layer_{i}.pt")
    ntok = idx.shape[0] * idx.shape[1]
    cnt = torch.bincount(idx.flatten(), minlength=E).float()
    w2 = torch.zeros(E).index_add_(0, idx.flatten(), w.flatten() ** 2) / cnt.clamp(min=1)
    hits, acc = lru_hits(idx)
    p = cnt / ntok
    h = hits / acc.clamp(min=1)
    stats.append(dict(p=p, h=h, dimp=p * w2 * (q["abserr3"] - q["abserr4"]), t=p * (1 - h)))
    del q
dimp = torch.cat([s["dimp"] for s in stats]); tt = torch.cat([s["t"] for s in stats])
hh = torch.cat([s["h"] for s in stats])


def allocate(score, frac):
    budget = frac * tt.sum()
    sel = torch.zeros_like(tt, dtype=torch.bool); used = 0.0
    for j in torch.argsort(score, descending=True).tolist():
        if used + tt[j] <= budget:
            sel[j] = True; used += tt[j].item()
    return sel.view(NL, E)


ALLOC = {
    "Imp25": allocate(dimp, 0.25), "Traf25": allocate(dimp / tt.clamp(min=1e-6), 0.25),
    "Imp50": allocate(dimp, 0.50), "Traf50": allocate(dimp / tt.clamp(min=1e-6), 0.50),
}
VARIANTS = {"V1_rtn4": ("rtn4", None, 0), "G4": ("g", "all4", 0), "G3": ("g", "all3", 0)}
for k in ALLOC:
    VARIANTS[k] = ("g", k, 0)
VARIANTS["Traf50_pula"] = ("g", "Traf50", 0.9)
alloc_info = {k: dict(frac_4b=v.float().mean().item(),
                      frac_4b_entre_quentes=(v.flatten() & (hh > 0.5)).sum().item() / max(v.sum().item(), 1))
              for k, v in ALLOC.items()}
print("alocacao", json.dumps(alloc_info), flush=True)

# ---------- avaliacao ----------
vn = list(VARIANTS)
cs = rope(T)
h0 = torch.load("ref/hpre_0.pt")[ncal:]
Hs = {v: h0.clone() for v in vn}
t0 = time.time()
for i in range(NL):
    L = load_layer(i)
    q = torch.load(f"q3/layer_{i}.pt")
    W = {"rtn4": (torch.cat([rtn4(torch.cat([L["gate"], L["up"]], 1)[e0:e0 + 8].float()).bfloat16() for e0 in range(0, E, 8)]),
                  torch.cat([rtn4(L["down"][e0:e0 + 8].float()).bfloat16() for e0 in range(0, E, 8)])),
         3: (dequant(q, "gu", 3, i), dequant(q, "d", 3, i)),
         4: (dequant(q, "gu", 4, i), dequant(q, "d", 4, i))}
    del q; gc.collect()
    for v in vn:
        kind, al, skip = VARIANTS[v]
        if kind == "rtn4":
            sel = lambda e: W["rtn4"]
        else:
            m = torch.ones(E, dtype=torch.bool) if al == "all4" else torch.zeros(E, dtype=torch.bool) if al == "all3" else ALLOC[al][i]
            sel = lambda e, m=m: W[4] if m[e] else W[3]

        def efn(e, xs, rows, slot, sel=sel):
            gu, dn = sel(e)
            g, u = (xs @ gu[e].T).split(FF, -1)
            return (F.silu(g) * u) @ dn[e].T

        h = Hs[v]
        for s in range(0, S, 4):
            hb = attn(L, h[s:s + 4], cs)
            x = rms(hb, L["post_attention_layernorm.weight"]).reshape(-1, D)
            _, idx, w = route(L, x)
            if skip:
                wn = w / w.sum(-1, keepdim=True)
                w = w.masked_fill((wn.cumsum(-1) - wn) >= skip, 0)
            hb = hb + moe_dense(None, None, None, x, idx, w, efn).view_as(hb)
            h[s:s + 4] = hb
    del L, W; gc.collect()
    print(f"camada {i} ok ({time.time()-t0:.0f}s)", flush=True)

# ---------- trafego real nos conjuntos de avaliacao (roteamento BF16, cache LRU de 25%) ----------
def traffic(v):
    kind, al, skip = VARIANTS[v]
    tot = 0.0
    for i in range(NL):
        rt = torch.load(f"ref/route_{i}.pt")
        idx = rt["idx"][ncal:].long(); w = rt["w"][ncal:].float()
        if skip:
            wn = w / w.sum(-1, keepdim=True)
            idx = torch.where((wn.cumsum(-1) - wn) >= skip, -1, idx)
        if kind == "rtn4":
            bpw = torch.full((E,), 4.5)
        else:
            m = torch.ones(E, dtype=torch.bool) if al == "all4" else torch.zeros(E, dtype=torch.bool) if al == "all3" else ALLOC[al][i]
            bpw = torch.where(m, 4.25, 3.25)
        c = OrderedDict()
        for e in idx.view(-1).tolist():
            if e < 0:
                continue
            if e in c:
                c.move_to_end(e)
            else:
                tot += PAR * bpw[e].item() / 8
                c[e] = 1
                if len(c) > CAP:
                    c.popitem(last=False)
    return tot / (S * T) / 1e6


res = {"alocacao": alloc_info}
for v in vn:
    h = Hs[v]; r = {}; off = 0
    for n, ns in zip(ev_names, sizes[1:]):
        lpr = torch.load(f"ref/lp_{n}.pt")
        kl = nll = 0.0
        for s in range(ns):
            lq = head(h[off + s:off + s + 1])[0]; lp = lpr[s].float()
            kl += (lp.exp() * (lp - lq)).sum(-1)[:-1].mean().item()
            nll += -lq[:-1].gather(-1, ids[off + s, 1:, None]).mean().item()
        r[n] = dict(KL=kl / ns, PPL=math.exp(nll / ns)); off += ns
    r["MB_SSD_por_token_cache25"] = traffic(v)
    res[v] = r
    print(v, json.dumps(r), flush=True)
json.dump(res, open("res/mb5.json", "w"), indent=1)
