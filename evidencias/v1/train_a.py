"""Experimento A (Aposta 1): arquitetura esparsa treinada com backprop + STE.

- codebooks ternarios, chaves do roteador e vies: latentes float, Adam, STE no forward;
- indices de 6 bits (linhas PQ): cada linha tem um acumulador latente u (d floats, float16) que
  recebe o gradiente STE dL/d(linha quantizada); o indice e o argmax do cosseno entre u e as
  palavras do codebook (requantizacao so das linhas tocadas no passo).
Os latentes existem apenas no treino; o arquivo final contem so trits, indices e chaves."""
import os, sys, time, math, subprocess
import numpy as np
import torch
import common
from common import SparseCfg as C, T, BATCH, SEED, Log, save_json, peak_rss_mb
from sparse_model import SparseModel, tern_np, virtual_weights
from metrics import nll, evaluate, codebook_report, LN2
from check_kernel import static_check, equivalence

LR_CODEBOOK = 3e-3
LR_KAPPA = 1e-2
LR_BIAS = 3e-2
LR_ROWS = 0.3


def init_latents(cb_tern, idx):
    """u inicial = palavra de codigo atribuida. cb_tern (M,K,ds), idx (R,M) uint8 -> (R,d) float16."""
    ar = torch.arange(C.M)
    if os.environ.get("SUBV_LATENT_MMAP"):       # opcional: latentes em arquivo mapeado (maquinas com pouca RAM)
        init_latents.n = getattr(init_latents, "n", 0) + 1
        mm = np.memmap(os.path.join(common.OUT_DIR, "latentes_%d.tmp" % init_latents.n), dtype=np.float16, mode="w+",
                       shape=(idx.shape[0], C.d))
        out = torch.from_numpy(mm)
    else:
        out = torch.empty(idx.shape[0], C.d, dtype=torch.float16)
    for a in range(0, idx.shape[0], 65536):
        u = cb_tern[ar, idx[a:a + 65536].long()].reshape(-1, C.d)
        out[a:a + 65536] = (u / (u.pow(2).mean(-1, keepdim=True).sqrt() + 1e-20)).half()
    return out


def update_rows(U, idx, rows, coef, vec_idx, vecs, cb_tern, lr):
    """Passo STE esparso nas linhas tocadas. Devolve (linhas tocadas, indices trocados)."""
    keep = coef != 0
    rows, coef, vec_idx = rows[keep], coef[keep], vec_idx[keep]
    if rows.numel() == 0:
        return 0, 0
    uniq, inv = torch.unique(rows, return_inverse=True)
    G = torch.zeros(len(uniq), C.d)
    for a in range(0, len(rows), 32768):
        G.index_add_(0, inv[a:a + 32768], coef[a:a + 32768, None] * vecs[vec_idx[a:a + 32768]])
    return apply_rows(U, idx, uniq, G, cb_tern, lr)


def apply_rows(U, idx, uniq, G, cb_tern, lr):
    G = G / (G.pow(2).mean(-1, keepdim=True).sqrt() + 1e-20)
    u = U[uniq].float() - lr * G
    u = u / (u.pow(2).mean(-1, keepdim=True).sqrt() + 1e-20)
    U[uniq] = u.half()
    nrm = cb_tern.abs().sum(-1).clamp(min=1.0).sqrt()                      # (M,K)
    sims = torch.einsum("umd,mkd->umk", u.view(-1, C.M, C.ds), cb_tern) / nrm
    new = sims.argmax(-1).to(torch.uint8)
    changed = int((new != idx[uniq]).sum())
    idx[uniq] = new
    return len(uniq), changed


def main(n_tokens):
    torch.manual_seed(SEED)
    log = Log("exp_a")
    data = common.load_data()
    batches = common.train_batches(data["train"], n_tokens)
    steps = len(batches)
    model = SparseModel(SEED)
    log("Experimento A: pesos virtuais=%d  passos=%d  tokens=%d" % (virtual_weights(), steps, steps * BATCH * T))
    with torch.no_grad():
        Uk = [init_latents(tern_np(model.Ck[l]), model.key_idx[l].view(-1, C.M)) for l in range(C.L)]
        Uv = [init_latents(tern_np(model.Cv[l]), model.val_idx[l].view(-1, C.M)) for l in range(C.L)]
        Ui = init_latents(tern_np(model.Cin), model.in_idx)
        Uo = init_latents(tern_np(model.Cout), model.out_idx)
    log("latentes de treino alocados; RSS=%.0f MB" % peak_rss_mb())
    opt = torch.optim.Adam([{"params": [model.Ck, model.Cv, model.Cin, model.Cout], "lr": LR_CODEBOOK},
                            {"params": [model.kappa], "lr": LR_KAPPA},
                            {"params": [model.bias], "lr": LR_BIAS}], betas=(0.9, 0.99))
    warm = max(1, steps // 20)
    sf = lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, sf)
    val = common.eval_windows(data["valid"], common.CURVE_WINDOWS)
    ck = max(1, steps // common.CURVE_POINTS)
    curve = []
    N = BATCH * T
    nidx = torch.arange(N).view(N, 1, 1).expand(N, C.k, C.s).reshape(-1)
    kidx = torch.arange(N * C.k).view(N, C.k, 1).expand(N, C.k, C.s).reshape(-1)
    t0 = time.time()
    run = None
    for i in range(steps):
        w = torch.from_numpy(batches[i].astype(np.int64))
        logits, info = model(w[:, :T], collect=True)
        loss = nll(logits, w[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        lr_rows = LR_ROWS * sf(i)
        touched = flips = 0
        with torch.no_grad():
            for l, li in enumerate(info["layers"]):
                rows = (li["sel"].unsqueeze(-1) * C.P + li["fi"]).reshape(-1)
                a, b = update_rows(Uk[l], model.key_idx[l].view(-1, C.M), rows, li["fs"].grad.reshape(-1), nidx,
                                   li["z"], tern_np(model.Ck[l]), lr_rows)
                c, e = update_rows(Uv[l], model.val_idx[l].view(-1, C.M), rows, li["q"].reshape(-1), kidx,
                                   li["ye"].grad.reshape(N * C.k, C.d), tern_np(model.Cv[l]), lr_rows)
                touched += a + c; flips += b + e
            update_rows(Ui, model.in_idx, w[:, :T].reshape(-1), torch.ones(N), torch.arange(N),
                        info["x0"].grad.reshape(N, C.d), tern_np(model.Cin), lr_rows)
            apply_rows(Uo, model.out_idx, torch.arange(C.V), logits.grad.t() @ info["xl"], tern_np(model.Cout), lr_rows)
        opt.step(); sched.step()
        model.refresh_keys()
        lv = loss.item() / LN2
        run = lv if run is None else 0.95 * run + 0.05 * lv
        if i % 50 == 0 or i == steps - 1:
            log("passo %5d  bpc_treino %.4f (media %.4f)  linhas_tocadas %d  indices_trocados %d  %.0f tok/s"
                % (i, lv, run, touched, flips, (i + 1) * N / (time.time() - t0)))
        if (i + 1) % ck == 0:
            v = evaluate(model, val)["bpc"]
            curve.append([(i + 1) * N, v])
            log("   CURVA tokens %9d  valid bpc %.4f" % ((i + 1) * N, v))
        del logits, info, loss
    train_s = time.time() - t0
    rss_train = peak_rss_mb()
    path = os.path.join(common.OUT_DIR, "exp_a.lsp")
    model.export(path)
    del Uk, Uv, Ui, Uo
    finish(log, "exp_a", "A_esparso_backprop_STE", path, data, steps, train_s, rss_train, {"curva_valid": curve})


def finish(log, tag, nome, path, data, steps, train_s, rss_train, extra):
    """Comum a A e B: recarrega o ARQUIVO, mede o teste, as rachaduras e a equivalencia com o nucleo inteiro."""
    m2 = SparseModel(1)
    m2.load_file(path)
    bad = static_check()
    diff, maxabs, total = equivalence(m2, path, common.eval_windows(data["test"], 4))
    log("nucleo inteiro: verificacao estatica %s; logits diferentes %d de %d (max |dif| %d)"
        % ("OK" if not bad else bad, diff, total, maxabs))
    ev = evaluate(m2, common.eval_windows(data["test"]), stats=True)
    rep = codebook_report(m2, ev)
    res = {"nome": nome, "pesos_virtuais": virtual_weights(), "bytes_em_disco": os.path.getsize(path),
           "tokens_de_treino": int(steps * BATCH * T), "test_bpc": ev["bpc"],
           "treino_tok_por_s": steps * BATCH * T / train_s, "inferencia_pytorch_tok_por_s": ev["tok_per_s"],
           "ram_pico_treino_mb": rss_train, "treino_segundos": train_s,
           "nucleo_inteiro_estatico_ok": not bad, "nucleo_inteiro_logits_diferentes": diff,
           "nucleo_inteiro_logits_comparados": total, "codebooks": rep,
           "treino_bpc_amostra": evaluate(m2, common.eval_windows(data["train"], 256))["bpc"]}
    res.update(extra)
    log("RESULTADO", {k: v for k, v in res.items() if k != "codebooks"})
    for fam in ("key", "val", "in", "out", "roteador"):
        log("  codebooks/%s" % fam, rep[fam])
    save_json(tag, res)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SUBV_THREADS", os.cpu_count())))
    main(int(sys.argv[1]))
