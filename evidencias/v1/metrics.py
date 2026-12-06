"""Avaliacao e instrumentacao comuns aos modelos esparsos (A e B)."""
import time
import numpy as np
import torch
from common import SparseCfg as C, T, entropy_bits

LN2 = float(np.log(2.0))
SCALE = float(1 << C.logit_shift)


def nll(logits, tgt):
    """Perda em nats; logits inteiros / 2^logit_shift. Unico ponto com float: medir a perda."""
    return torch.nn.functional.cross_entropy(logits / SCALE, tgt)


@torch.no_grad()
def evaluate(model, windows, bs=16, stats=False):
    """windows: (n, T+1) uint8. Devolve bpc e, se stats, contagens de uso."""
    n = windows.shape[0]
    tot, cnt = 0.0, 0
    use = np.zeros((C.L, C.E), np.int64)
    dyn_k = np.zeros((C.L, C.M, C.K), np.float64)
    dyn_v = np.zeros((C.L, C.M, C.K), np.float64)
    rows_fired = [set() for _ in range(C.L)] if stats else None
    t0 = time.time()
    for a in range(0, n, bs):
        w = torch.from_numpy(windows[a:a + bs].astype(np.int64))
        logits, info = model(w[:, :T], collect=stats)
        tgt = w[:, 1:].reshape(-1)
        tot += float(torch.nn.functional.cross_entropy(logits / SCALE, tgt, reduction="sum"))
        cnt += tgt.numel()
        if stats:
            for l, li in enumerate(info["layers"]):
                use[l] += np.bincount(li["sel"].numpy().ravel(), minlength=C.E)
                dyn_v[l] += li["h"].sum((0, 1)).view(C.M, C.K).numpy()
                live = li["q"] > 0
                kc = model.key_idx[l][li["sel"].unsqueeze(-1), li["fi"]].long()      # (N,k,s,M)
                kc = (kc + model.offs)[live]                                         # (n_vivos, M)
                dyn_k[l] += np.bincount(kc.numpy().ravel(), minlength=C.M * C.K).reshape(C.M, C.K)
                rid = (li["sel"].unsqueeze(-1) * C.P + li["fi"])[live]
                rows_fired[l].update(np.unique(rid.numpy()).tolist())
    out = {"bpc": tot / cnt / LN2, "tokens": cnt, "tok_per_s": cnt / (time.time() - t0)}
    if stats:
        out["expert_usage"] = use
        out["dyn_k"] = dyn_k
        out["dyn_v"] = dyn_v
        out["rows_fired_frac"] = [len(s) / float(C.E * C.P) for s in rows_fired]
    return out


def codebook_report(model, ev):
    """Rachadura 1: colapso dos codebooks. Entropia maxima = log2(K) = 6 bits.
    - estatica: distribuicao dos indices gravados no arquivo (todas as linhas);
    - dinamica: distribuicao das palavras efetivamente usadas pelas linhas que dispararam no teste;
    - geometria: palavras distintas por sub-espaco e fracao de trits nao nulos."""
    from sparse_model import tern_np
    rep = {}
    fams = [("key", model.key_idx, model.Ck, ev["dyn_k"]), ("val", model.val_idx, model.Cv, ev["dyn_v"])]
    for name, idx, cb, dyn in fams:
        st_ent, st_used, dy_ent, dy_used, uniq, nz = [], [], [], [], [], []
        for l in range(C.L):
            tern = tern_np(cb[l].detach()).numpy().astype(np.int8)
            a = idx[l].numpy().reshape(-1, C.M)
            for m in range(C.M):
                c = np.bincount(a[:, m], minlength=C.K)
                st_ent.append(entropy_bits(c)); st_used.append(float((c > 0).mean()))
                dy_ent.append(entropy_bits(dyn[l, m])); dy_used.append(float((dyn[l, m] > 0).mean()))
                uniq.append(len(np.unique(tern[m], axis=0)) / float(C.K))
                nz.append(float((tern[m] != 0).mean()))
        rep[name] = {
            "entropia_estatica_bits_min": min(st_ent), "entropia_estatica_bits_media": float(np.mean(st_ent)),
            "utilizacao_estatica_min": min(st_used),
            "entropia_dinamica_bits_min": min(dy_ent), "entropia_dinamica_bits_media": float(np.mean(dy_ent)),
            "utilizacao_dinamica_min": min(dy_used), "utilizacao_dinamica_media": float(np.mean(dy_used)),
            "palavras_distintas_frac_min": min(uniq), "trits_nao_nulos_media": float(np.mean(nz)),
        }
    for name, idx, cb in (("in", model.in_idx, model.Cin), ("out", model.out_idx, model.Cout)):
        tern = tern_np(cb.detach()).numpy().astype(np.int8)
        a = idx.numpy()
        ent = [entropy_bits(np.bincount(a[:, m], minlength=C.K)) for m in range(C.M)]
        rep[name] = {"entropia_estatica_bits_min": min(ent), "entropia_estatica_bits_media": float(np.mean(ent)),
                     "palavras_distintas_frac_min": min(len(np.unique(tern[m], axis=0)) / float(C.K) for m in range(C.M))}
    use = ev["expert_usage"]
    rep["roteador"] = {
        "especialistas_usados_frac": [float((use[l] > 0).mean()) for l in range(C.L)],
        "entropia_uso_bits": [entropy_bits(use[l]) for l in range(C.L)],
        "entropia_maxima_bits": float(np.log2(C.E)),
        "linhas_que_dispararam_frac": ev["rows_fired_frac"],
    }
    return rep
