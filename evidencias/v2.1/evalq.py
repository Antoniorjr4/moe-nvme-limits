"""MB1: quantiza camada a camada e avalia todas as variantes juntas (sem gravar pesos quantizados em disco).
Para cada camada: carrega BF16 -> quantiza (quant.run_layer) -> avanca o estado oculto de cada variante -> descarta.
KL final contra os log-probs de referencia BF16."""
import sys, time, json, torch
import torch.nn.functional as F
from lib import *
import quant

meta = torch.load("ref/meta.pt")
names, sizes = meta["names"], meta["sizes"]
ncal = sizes[0]
ev_names = names[1:]
ids = torch.cat([torch.load(f"data/{n}.pt") for n in ev_names])
S, T = ids.shape
PAR = 3 * D * FF

VARIANTS = {
    "V1_rtn4": dict(base="rtn4"),
    "Vq4n_tudo": dict(base="q4n"),
    "V3_q2": dict(base="q2"),
    "V4_q2_ref_top1": dict(base="q2", refine=1),
    "V4b_q2_ref_top2": dict(base="q2", refine=2),
    "V5_q2_comp32_top2": dict(base="q2", comp=32, comp_slots=2),
    "V6_q2_resid8_todos": dict(base="q2", comp=8, comp_slots=K),
    "V7_q2_ref_top1_pula": dict(base="q2", refine=1, skip=0.9),
    "V8_q2_pula": dict(base="q2", skip=0.9),
}
BITS = {"rtn4": 4.5, "q2": 2.25, "q4n": 4.25}


def make_efn(v, Qd):
    bgu, bd = Qd[f"{v['base']}_gu"], Qd[f"{v['base']}_d"]
    ref = v.get("refine", 0); r = v.get("comp", 0); cs_ = v.get("comp_slots", 0)
    if ref:
        rgu, rd = Qd["q4n_gu"], Qd["q4n_d"]
    if r:
        Agu, Bgu = Qd["cA_gu"][:, :, :r], Qd["cB_gu"][:, :r, :]
        Ad, Bd = Qd["cA_d"][:, :, :r], Qd["cB_d"][:, :r, :]

    def efn(e, xs, rows, slot):
        gu = xs @ bgu[e].T
        if ref:
            m = slot < ref
            if m.any():
                gu[m] = xs[m] @ rgu[e].T
        if r:
            m = slot < cs_
            if m.any():
                gu[m] += (xs[m] @ Bgu[e].T) @ Agu[e].T
        g, u = gu.split(FF, -1)
        a = F.silu(g) * u
        y = a @ bd[e].T
        if ref:
            m = slot < ref
            if m.any():
                y[m] = a[m] @ rd[e].T
        if r:
            m = slot < cs_
            if m.any():
                y[m] += (a[m] @ Bd[e].T) @ Ad[e].T
        return y
    return efn


def main(vnames):
    cs = rope(T)
    h0 = torch.load("ref/hpre_0.pt")[ncal:]
    H = {vn: h0.clone() for vn in vnames}
    st = {vn: dict(bytes=0.0, skip=0, ref=0) for vn in vnames}
    relerr = []
    t0 = time.time()
    for i in range(NL):
        Qd = quant.run_layer(i)
        relerr.append({k: (v.mean().item() if k.startswith("relerr") else v.tolist()) for k, v in Qd.items() if k.startswith(("relerr", "hist"))})
        L = load_layer(i)
        for vn in vnames:
            v = VARIANTS[vn]; h = H[vn]; efn = make_efn(v, Qd)
            for s in range(0, S, 4):
                hb = attn(L, h[s:s + 4], cs)
                x = rms(hb, L["post_attention_layernorm.weight"]).reshape(-1, D)
                _, idx, w = route(L, x)
                if v.get("skip"):
                    wn = w / w.sum(-1, keepdim=True)
                    drop = (wn.cumsum(-1) - wn) >= v["skip"]
                    st[vn]["skip"] += drop.sum().item()
                    w = w.masked_fill(drop, 0)
                hb = hb + moe_dense(None, None, None, x, idx, w, efn).view_as(hb)
                h[s:s + 4] = hb
                act = w > 0
                st[vn]["bytes"] += act.sum().item() * PAR * BITS[v["base"]] / 8
                if v.get("refine"):
                    nr = act[:, :v["refine"]].sum().item(); st[vn]["ref"] += nr
                    st[vn]["bytes"] += nr * PAR * 2 / 8
                if v.get("comp"):
                    st[vn]["bytes"] += act[:, :v["comp_slots"]].sum().item() * v["comp"] * (2 * FF + D + D + FF)
        del L, Qd, efn
        import gc; gc.collect()
        print(f"camada {i}: variantes avancadas ({time.time()-t0:.0f}s)", flush=True)
    ntoks = S * T
    allres = {"erro_relativo_hessiana_por_camada": relerr}
    for vn in vnames:
        v = VARIANTS[vn]; h = H[vn]; res = {}; off = 0
        for n, ns in zip(ev_names, sizes[1:]):
            lpr = torch.load(f"ref/lp_{n}.pt")
            kl = nll = top1 = 0.0
            for s in range(ns):
                lq = head(h[off + s:off + s + 1])[0]
                lp = lpr[s].float()
                kl += (lp.exp() * (lp - lq)).sum(-1)[:-1].mean().item()
                nll += -lq[:-1].gather(-1, ids[off + s, 1:, None]).mean().item()
                top1 += (lq.argmax(-1) == lp.argmax(-1)).float().mean().item()
            res[n] = dict(KL=kl / ns, PPL=math.exp(nll / ns), concord_top1=top1 / ns)
            off += ns
        r = v.get("comp", 0)
        res["MB_especialistas_por_token"] = st[vn]["bytes"] / ntoks / 1e6
        res["frac_pulados"] = st[vn]["skip"] / (ntoks * NL * K)
        res["RAM_residente_extra_MB"] = NL * E * r * (2 * FF + D + D + FF) / 1e6 if (r and v["comp_slots"] == K) else 0.0
        allres[vn] = res
        print(vn, json.dumps(res), flush=True)
    json.dump(allres, open("res/mb1.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs("res", exist_ok=True)
    main(sys.argv[1:] or list(VARIANTS))
