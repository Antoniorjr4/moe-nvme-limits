"""MB3: roteador sombra pre-atencao, sem re-treino.
Preve os K especialistas da camada L+1 (e L+2) a partir do estado h_L ANTES da atencao da camada L.
Preditores:
  raw   : gate_{L+d} aplicado a RMSNorm(h_L) * w_norm_{L+d} (zero parametros novos)
  diag  : correcao afim diagonal (a, c) ajustada por minimos quadrados nos tokens de calibracao
  lr64  : diag + correcao de posto 64 (ridge), para ver quanto sobra
Ajuste: tokens de calibracao (WikiText). Teste: conjuntos de avaliacao (wiki, codigo, pt), roteamento real."""
import json, time, torch
from lib import *

meta = torch.load("ref/meta.pt"); ncal = meta["sizes"][0]
T = 1024
NCAL_T = ncal * T
res = {}
t0 = time.time()
gates = [W(f"model.layers.{i}.mlp.gate.weight").float() for i in range(NL)]
pnorm = [W(f"model.layers.{i}.post_attention_layernorm.weight").float() for i in range(NL)]
routes = [torch.load(f"ref/route_{i}.pt")["idx"].view(-1, K).long() for i in range(NL)]
wts = [torch.load(f"ref/route_{i}.pt")["w"].view(-1, K).float() for i in range(NL)]
sizes = meta["sizes"][1:]; names = meta["names"][1:]


def zn(h):
    hf = h.float()
    return hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS)


def score(logits, ridx, rw):
    pred = logits.topk(K, -1).indices
    hit = (pred[:, :, None] == ridx[:, None, :]).any(1)          # [N,K] real coberto?
    return dict(recall=hit.float().mean().item(),
                top1=hit[:, 0].float().mean().item(),
                massa=((hit.float() * rw).sum(-1) / rw.sum(-1)).mean().item())


for dist in [1, 2]:
    for L in range(NL - dist):
        tgt = L + dist
        z = zn(torch.load(f"ref/hpre_{L}.pt").view(-1, D))         # [N,D]
        Xt = torch.load(f"ref/xmoe_cal_{tgt}.pt").float()           # entrada real do MoE da camada alvo (calib)
        zc, ze = z[:NCAL_T], z[NCAL_T:]
        # diag: x ~ a*z + c por dimensao
        mz, mx = zc.mean(0), Xt.mean(0)
        a = ((zc - mz) * (Xt - mx)).mean(0) / (zc - mz).pow(2).mean(0).clamp(min=1e-8)
        c = mx - a * mz
        # posto 64 sobre o residuo (ridge)
        R = Xt - (a * zc + c)
        zc_ = zc - mz
        Wf = torch.linalg.solve(zc_.T @ zc_ + 1e-1 * NCAL_T * torch.eye(D) * 1e-3, zc_.T @ (R - R.mean(0)))
        U, Sv, Vh = torch.linalg.svd(Wf, full_matrices=False)
        Wlr = (U[:, :64] * Sv[:64]) @ Vh[:64]
        ridx = routes[tgt][NCAL_T:]; rw = wts[tgt][NCAL_T:]
        G_ = gates[tgt]
        preds = {
            "raw": (ze * pnorm[tgt]) @ G_.T,
            "diag": (a * ze + c) @ G_.T,
            "lr64": (a * ze + c + (ze - mz) @ Wlr + R.mean(0)) @ G_.T,
        }
        for pn, lg in preds.items():
            off = 0
            for n, ns in zip(names, sizes):
                sl = slice(off * T, (off + ns) * T)
                r = score(lg[sl], ridx[sl], rw[sl])
                for k_, v_ in r.items():
                    res.setdefault(f"d{dist}_{pn}_{n}_{k_}", []).append(v_)
                off += ns
        print(f"dist {dist} camada {L}->{tgt}: recall diag(wiki)={res[f'd{dist}_diag_eval_wiki_recall'][-1]:.3f} "
              f"raw={res[f'd{dist}_raw_eval_wiki_recall'][-1]:.3f} lr64={res[f'd{dist}_lr64_eval_wiki_recall'][-1]:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

summary = {k: sum(v) / len(v) for k, v in res.items()}
summary["bytes_diag_total_MB"] = (NL - 1) * 2 * D * 2 / 1e6 * 2       # a,c para L+1 e L+2, fp16
summary["bytes_lr64_total_MB"] = (NL - 1) * 2 * D * 64 * 2 / 1e6 * 2
json.dump({"media": summary, "por_camada": res}, open("res/mb3.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
