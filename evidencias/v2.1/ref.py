"""Passe de referencia BF16, camada a camada.
Grava: estado pre-atencao h_L (MB3), entrada do MoE (calibracao, MB1), roteamento real (MB3/MB4/MB2)
e log-probs de referencia dos conjuntos de avaliacao (MB1)."""
import os, time, torch
from lib import *

os.makedirs("ref", exist_ok=True)
sets = {n: torch.load(f"data/{n}.pt") for n in ["calib", "eval_wiki", "eval_code", "eval_pt"]}
names = list(sets)
ids = torch.cat([sets[n] for n in names])            # [S,T]
S, T = ids.shape
cs = rope(T)
h = embed(ids)                                        # bf16 [S,T,D]
ncal = sets["calib"].shape[0]
BS = 4
t0 = time.time()
for i in range(NL):
    L = load_layer(i)
    torch.save(h.clone(), f"ref/hpre_{i}.pt")
    idx_all, w_all, xm_cal = [], [], []
    for s in range(0, S, BS):
        hb = attn(L, h[s:s + BS], cs)
        x = rms(hb, L["post_attention_layernorm.weight"]).reshape(-1, D)
        _, idx, w = route(L, x)
        hb = hb + moe_dense(L["gate"], L["up"], L["down"], x, idx, w).view_as(hb)
        h[s:s + BS] = hb
        idx_all.append(idx.to(torch.uint8)); w_all.append(w.half())
        if s < ncal:
            xm_cal.append(x.clone())
    torch.save({"idx": torch.cat(idx_all).view(S, T, K), "w": torch.cat(w_all).view(S, T, K)}, f"ref/route_{i}.pt")
    torch.save(torch.cat(xm_cal), f"ref/xmoe_cal_{i}.pt")
    print(f"camada {i} ok, {time.time()-t0:.0f}s", flush=True)
    del L

torch.save(h, "ref/hfinal.pt")
off = ncal
for n in names[1:]:
    n_s = sets[n].shape[0]
    lps, nll = [], 0.0
    for s in range(n_s):
        lp = head(h[off + s:off + s + 1])[0]           # [T,V]
        tgt = ids[off + s, 1:]
        nll += -lp[:-1].gather(-1, tgt[:, None]).sum().item()
        lps.append(lp.half())
    torch.save(torch.stack(lps), f"ref/lp_{n}.pt")
    print(n, "PPL ref", round(math.exp(nll / (n_s * (T - 1))), 3), flush=True)
    off += n_s
torch.save({"names": names, "sizes": [sets[n].shape[0] for n in names]}, "ref/meta.pt")
