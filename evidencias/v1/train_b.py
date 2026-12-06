"""Experimento B (Aposta 2): MESMA arquitetura esparsa, treinada somente com Vigilia/Sono (Bloco 4).

Nenhum gradiente e calculado (torch.set_grad_enabled(False) no processo inteiro).
Os codebooks ternarios ficam fixos (aleatorios, semente fixa): o Bloco 4 so define trocas de
indice, vies e alocacao de chaves do roteador.

VIGILIA (propor, nada e alterado no modelo):
  erro e = E_out[alvo] - E_out[previsto] (so onde a previsao errou), difundido a todas as camadas
  pela via residual (B_l = identidade; ver README).
  - linha de valor que disparou: candidato por sub-espaco c* = argmax_k <Cv_j[k], e_j>
  - linha de chave que disparou e ajudou (<v_i, e> > 0): c* = argmax_k <Ck_j[k], z_j>
  - linha de saida do alvo: argmax_k <Cout_j[k], x_j>; do previsto errado: argmin
  - linha de entrada do byte atual: argmax_k <Cin_j[k], e_j>
  Cada (linha, sub-espaco) guarda UM candidato e UM contador de pressao (voto majoritario, 1 voto por disparo).
SONO (verificar, so passes forward):
  trocas com pressao >= TAU sao aplicadas em grupos (quantis de pressao); cada grupo so e gravado se
  d_replay < -EPS  e  d_ancora <= +DELTA ; grupo rejeitado e dividido ao meio uma vez.
  Alocacao: especialistas sem uso recebem como chave a assinatura das posicoes de maior surpresa
  (tambem verificada como grupo)."""
import os, sys, time, math
import numpy as np
import torch
import common
from common import SparseCfg as C, T, BATCH, SEED, Log, peak_rss_mb
from sparse_model import SparseModel, tern_np, virtual_weights
from metrics import LN2, SCALE
from train_a import finish

TAU = 3              # pressao minima (votos liquidos concordantes) para uma troca ir ao sono
EPS = 0.0005         # nats: melhora minima no replay
DELTA = 0.002        # nats: piora maxima tolerada na ancora
SLEEP_EVERY = 32     # lotes de vigilia entre sonos (65.536 tokens)
GROUPS = 4           # grupos por tabela e por camada (quantis de pressao, maior primeiro)
N_REPLAY = 8         # janelas de replay por teste
N_ANCHOR_DEC = 8     # janelas de ancora usadas na decisao
N_ANCHOR = 64        # janelas de ancora no total (as 56 restantes nunca entram na decisao)
REPLAY_BATCHES = 256 # buffer de replay = ultimos 256 lotes (524.288 tokens ~ 512 KB)
ALLOC = 34           # 1% dos especialistas por camada e por sono, no maximo
LR_BIAS = 16.0       # nats: passo do vies proposto = LR_BIAS * (erros_alvo - erros_previsto) / tokens


class Pressure:
    """Um candidato (uint8) e um contador (int32) por (linha, sub-espaco)."""

    def __init__(self, rows):
        self.cand = np.zeros((rows, C.M), np.uint8)
        self.cnt = np.zeros((rows, C.M), np.int32)

    def vote(self, rows, cands, w):
        """rows (I,), cands (I,M), w (I,) inteiros. Voto majoritario ponderado (Boyer-Moore) por lote."""
        if len(rows) == 0:
            return
        key = (rows[:, None].astype(np.int64) * C.M + np.arange(C.M)[None, :]).ravel()
        kc = key * C.K + cands.astype(np.int64).ravel()
        u, inv = np.unique(kc, return_inverse=True)
        ws = np.bincount(inv, weights=np.repeat(w, C.M)).astype(np.int64)
        uk, uc = u // C.K, (u % C.K).astype(np.uint8)
        order = np.lexsort((ws, uk))                   # por chave, peso crescente
        uk, uc, ws = uk[order], uc[order], ws[order]
        last = np.r_[uk[1:] != uk[:-1], True]          # maior peso de cada chave
        k1, c1, w1 = uk[last], uc[last], ws[last]
        cand, cnt = self.cand.reshape(-1), self.cnt.reshape(-1)
        same = cand[k1] == c1
        new = cnt[k1] + np.where(same, w1, -w1)
        flip = new < 0
        cand[k1] = np.where(flip, c1, cand[k1])
        cnt[k1] = np.where(flip, -new, new)


def main(n_tokens):
    torch.set_grad_enabled(False)                      # Experimento B: nenhum gradiente, em lugar nenhum
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    log = Log("exp_b")
    data = common.load_data()
    batches = common.train_batches(data["train"], n_tokens)
    steps = len(batches)
    model = SparseModel(SEED)                          # mesma inicializacao do Experimento A
    log("Experimento B: pesos virtuais=%d  passos=%d  tokens=%d  (sem gradiente)" % (virtual_weights(), steps, steps * BATCH * T))
    arM = torch.arange(C.M)
    Ck = [tern_np(model.Ck[l]) for l in range(C.L)]
    Cv = [tern_np(model.Cv[l]) for l in range(C.L)]
    Cin, Cout = tern_np(model.Cin), tern_np(model.Cout)
    R = C.E * C.P
    Pk = [Pressure(R) for _ in range(C.L)]
    Pv = [Pressure(R) for _ in range(C.L)]
    Pin, Pout = Pressure(C.V), Pressure(C.V)
    bias_pend = np.zeros(C.V, np.int64)
    usage = np.zeros((C.L, C.E), np.int64)
    wake_tokens = 0
    fwd_tokens = 0                                     # todos os passes forward (vigilia + sono)
    anchor = batches[:16].reshape(-1, T + 1)[:N_ANCHOR]            # primeiros tokens vistos = "dominio antigo"
    anc_dec = torch.from_numpy(anchor[:N_ANCHOR_DEC].astype(np.int64))
    anc_held = torch.from_numpy(anchor[N_ANCHOR_DEC:].astype(np.int64))
    N = BATCH * T
    stats = dict(sonos=0, trocas_propostas=0, trocas_aceitas=0, trocas_rejeitadas=0, grupos_aceitos=0,
                 grupos_rejeitados=0, aloc_aceitas=0, aloc_rejeitadas=0, vies_aceitos=0, vies_rejeitados=0)
    hist = []
    best_dec, best_held = float("inf"), float("inf")
    worst_dec = worst_held = 0.0

    def mean_nll(logits, tgt, n_first):
        """Perda media separada: primeiras n_first janelas (replay) e demais (ancora de decisao)."""
        lp = torch.nn.functional.cross_entropy(logits / SCALE, tgt, reduction="none").view(-1, T).mean(1)
        return float(lp[:n_first].mean()), float(lp[n_first:].mean())

    def held_nll():
        nonlocal fwd_tokens
        tot = 0.0
        for a in range(0, anc_held.shape[0], 16):
            w = anc_held[a:a + 16]
            lg, _ = model(w[:, :T])
            tot += float(torch.nn.functional.cross_entropy(lg / SCALE, w[:, 1:].reshape(-1), reduction="sum"))
            fwd_tokens += w[:, :T].numel()
        return tot / (anc_held.shape[0] * T)

    # ------------------------------------------------------------------ SONO
    def sleep(upto):
        nonlocal fwd_tokens, best_dec, best_held, worst_dec, worst_held, bias_pend, usage, wake_tokens
        t_s = time.time()
        lo = max(0, upto - REPLAY_BATCHES)
        pool = batches[lo:upto].reshape(-1, T + 1)
        rep = torch.from_numpy(pool[rng.choice(len(pool), N_REPLAY, replace=False)].astype(np.int64))
        w = torch.cat([rep, anc_dec], 0)
        tok, tgt = w[:, :T], w[:, 1:].reshape(-1)

        def full():
            nonlocal fwd_tokens
            lg, info = model(tok, collect=True, keep_x=True)
            fwd_tokens += tok.numel()
            return lg, info

        def partial(l, xs):
            nonlocal fwd_tokens
            lg, _ = model(tok, start=l, x_in=xs[l])
            fwd_tokens += tok.numel() * (C.L - l) // C.L
            return lg

        lg, info = full()
        base_r, base_a = mean_nll(lg, tgt, N_REPLAY)
        start_r, start_a = base_r, base_a
        acc = rej = gacc = grej = 0

        def test(apply, revert, layer):
            """Aplica um grupo, mede, mantem ou reverte. layer = primeira camada afetada."""
            nonlocal base_r, base_a, info
            apply()
            lg2 = partial(layer, info["xs"]) if layer > 0 else full()[0]
            r, a = mean_nll(lg2, tgt, N_REPLAY)
            if (r - base_r) < -EPS and (a - base_a) <= DELTA:
                base_r, base_a = r, a
                if layer < C.L:                        # entradas das camadas seguintes mudaram
                    _, info = full()
                return True
            revert()
            return False

        def try_flips(table, pr, sel_flat, layer):
            """table: tensor uint8 (linhas, M) (visao). sel_flat: posicoes achatadas (linha*M + j)."""
            nonlocal acc, rej, gacc, grej
            if len(sel_flat) == 0:
                return
            tf = table.reshape(-1)
            idx_t = torch.from_numpy(sel_flat)
            new = torch.from_numpy(pr.cand.reshape(-1)[sel_flat])
            queue = [np.arange(len(sel_flat))]
            depth = [0]
            while queue:
                part, dp = queue.pop(), depth.pop()
                it = idx_t[part]
                old = tf[it].clone()

                def ap():
                    tf[it] = new[part]

                def rv():
                    tf[it] = old

                if test(ap, rv, layer):
                    acc += len(part); gacc += 1
                else:
                    grej += 1
                    if dp == 0 and len(part) > 1:      # divide ao meio uma unica vez
                        h = len(part) // 2
                        queue += [part[:h], part[h:]]; depth += [1, 1]
                    else:
                        rej += len(part)
            pr.cnt.reshape(-1)[sel_flat] = 0           # decidido: zera a pressao

        def pending(table, pr):
            cur = table.reshape(-1, C.M).numpy()
            return np.flatnonzero(((pr.cnt >= TAU) & (pr.cand != cur)).reshape(-1))

        n_prop = 0
        # camadas de cima para baixo: testes das ultimas camadas reaproveitam as entradas em cache
        for l in range(C.L - 1, -1, -1):
            for table, pr in ((model.val_idx[l], Pv[l]), (model.key_idx[l], Pk[l])):
                pend = pending(table, pr)
                n_prop += len(pend)
                pend = pend[np.argsort(-pr.cnt.reshape(-1)[pend], kind="stable")]   # maior pressao primeiro
                for part in np.array_split(pend, GROUPS):
                    try_flips(table, pr, part, l)
        pend = pending(model.out_idx, Pout); n_prop += len(pend)
        try_flips(model.out_idx, Pout, pend, C.L)
        pend = pending(model.in_idx, Pin); n_prop += len(pend)
        try_flips(model.in_idx, Pin, pend, 0)
        # vies: passo inteiro e, se rejeitado, meio passo
        if wake_tokens > 0:
            dstep = torch.from_numpy(bias_pend.astype(np.float32)) * (LR_BIAS / wake_tokens)
            ok = False
            for frac in (1.0, 0.5):
                old = model.bias.clone()
                ok = test(lambda: model.bias.add_(torch.round(dstep * frac * SCALE) / SCALE),
                          lambda: model.bias.copy_(old), C.L)
                if ok:
                    break
            stats["vies_aceitos" if ok else "vies_rejeitados"] += 1
        # alocacao por surpresa: especialistas sem uso na vigilia <- assinaturas das posicoes de maior perda
        lg, info = full()
        ploss = torch.nn.functional.cross_entropy(lg / SCALE, tgt, reduction="none")[: N_REPLAY * T]
        top = torch.argsort(ploss, descending=True).numpy()
        for l in range(C.L - 1, -1, -1):
            free = np.flatnonzero(usage[l] == 0)[:ALLOC]
            if len(free) == 0:
                continue
            sigs = info["layers"][l]["sig"][top[: len(free)]]
            bits = np.unpackbits(sigs.view(np.uint8).reshape(-1, 8), axis=-1, bitorder="little").astype(np.float32)
            old = model.kappa[l][torch.from_numpy(free)].clone()

            fr = torch.from_numpy(free)

            def ap():
                model.kappa[l][fr] = torch.from_numpy(bits * 2 - 1)
                model.refresh_keys()

            def rv():
                model.kappa[l][fr] = old
                model.refresh_keys()

            if test(ap, rv, l):
                stats["aloc_aceitas"] += len(free)
            else:
                stats["aloc_rejeitadas"] += len(free)
        # ancora: esquecimento
        lg, _ = full()
        _, dec = mean_nll(lg, tgt, N_REPLAY)
        held = held_nll()
        worst_dec = max(worst_dec, dec - best_dec) if best_dec < float("inf") else 0.0
        worst_held = max(worst_held, held - best_held) if best_held < float("inf") else 0.0
        best_dec, best_held = min(best_dec, dec), min(best_held, held)
        stats["sonos"] += 1
        stats["trocas_propostas"] += n_prop
        stats["trocas_aceitas"] += acc; stats["trocas_rejeitadas"] += rej
        stats["grupos_aceitos"] += gacc; stats["grupos_rejeitados"] += grej
        hist.append(dict(lote=upto, propostas=n_prop, aceitas=acc, rejeitadas=rej, replay_antes_bpc=start_r / LN2,
                         replay_depois_bpc=base_r / LN2, ancora_decisao_bpc=dec / LN2, ancora_retida_bpc=held / LN2))
        log("SONO %2d (lote %4d): propostas %6d  aceitas %6d  rejeitadas %6d | grupos +%d/-%d | replay %.4f -> %.4f bpc | "
            "ancora decisao %.4f, retida %.4f bpc | %.0fs"
            % (stats["sonos"], upto, n_prop, acc, rej, gacc, grej, start_r / LN2, base_r / LN2, dec / LN2, held / LN2,
               time.time() - t_s))
        bias_pend[:] = 0
        usage[:] = 0
        wake_tokens = 0

    # ------------------------------------------------------------------ VIGILIA
    t0 = time.time()
    run = None
    for i in range(steps):
        w = torch.from_numpy(batches[i].astype(np.int64))
        tok, tgt = w[:, :T], w[:, 1:].reshape(-1)
        logits, info = model(tok, collect=True)
        fwd_tokens += N
        wake_tokens += N
        loss = float(torch.nn.functional.cross_entropy(logits / SCALE, tgt)) / LN2
        run = loss if run is None else 0.95 * run + 0.05 * loss
        pred = logits.argmax(-1)
        wr = torch.nonzero(pred != tgt).squeeze(1)
        if len(wr):
            Wout = Cout[arM, model.out_idx.long()].reshape(C.V, C.d)
            e = Wout[tgt[wr]] - Wout[pred[wr]]                              # (n,d) em {-2..2}
            bias_pend += np.bincount(tgt[wr].numpy(), minlength=C.V) - np.bincount(pred[wr].numpy(), minlength=C.V)
            n = len(wr)
            for l, li in enumerate(info["layers"]):
                usage[l] += np.bincount(li["sel"].numpy().ravel(), minlength=C.E)
                sel, fi, q = li["sel"][wr], li["fi"][wr], li["q"][wr]       # (n,k), (n,k,s), (n,k,s)
                rows = sel.unsqueeze(-1) * C.P + fi
                Tf = model.table(e, Cv[l])                                  # (n,M,K): LUT do erro
                cv = Tf.argmax(-1)                                          # candidato de valor por posicao
                b = model.val_idx[l][sel.unsqueeze(-1), fi].long() + model.offs
                help_ = torch.gather(Tf.reshape(n, -1), 1, b.view(n, -1)).view(n, C.k, C.s, C.M).sum(-1) > 0
                live = q > 0
                ck = li["Tz"][wr].argmax(-1)                                # candidato de chave por posicao
                pos = torch.arange(n).view(n, 1, 1).expand(n, C.k, C.s)
                Pv[l].vote(rows[live].numpy(), cv[pos[live]].numpy().astype(np.uint8), np.ones(int(live.sum()), np.int64))
                hk = live & help_
                Pk[l].vote(rows[hk].numpy(), ck[pos[hk]].numpy().astype(np.uint8), np.ones(int(hk.sum()), np.int64))
            To = info["To"][wr]
            one = np.ones(n, np.int64)
            Pout.vote(tgt[wr].numpy(), To.argmax(-1).numpy().astype(np.uint8), one)
            Pout.vote(pred[wr].numpy(), To.argmin(-1).numpy().astype(np.uint8), one)
            Pin.vote(tok.reshape(-1)[wr].numpy(), model.table(e, Cin).argmax(-1).numpy().astype(np.uint8), one)
        else:
            for l, li in enumerate(info["layers"]):
                usage[l] += np.bincount(li["sel"].numpy().ravel(), minlength=C.E)
        if i % 16 == 0 or i == steps - 1:
            log("vigilia lote %5d  bpc %.4f (media %.4f)  erros %d/%d  %.0f tok/s"
                % (i, loss, run, len(wr), N, (i + 1) * N / (time.time() - t0)))
        del logits, info
        if (i + 1) % SLEEP_EVERY == 0 or i == steps - 1:
            sleep(i + 1)
    train_s = time.time() - t0
    rss_train = peak_rss_mb()
    path = os.path.join(common.OUT_DIR, "exp_b.lsp")
    model.export(path)
    tot = max(1, stats["trocas_aceitas"] + stats["trocas_rejeitadas"])
    extra = {"sono": dict(stats, taxa_aceitacao=stats["trocas_aceitas"] / tot,
                          esquecimento_max_ancora_decisao_bpc=worst_dec / LN2,
                          esquecimento_max_ancora_retida_bpc=worst_held / LN2,
                          ancora_retida_final_menos_melhor_bpc=(hist[-1]["ancora_retida_bpc"] - best_held / LN2) if hist else None),
             "historico_sono": hist, "passes_forward_tokens_total": int(fwd_tokens),
             "gradientes_calculados": bool(torch.is_grad_enabled())}
    log("SONO total:", extra["sono"])
    finish(log, "exp_b", "B_esparso_vigilia_sono", path, data, steps, train_s, rss_train, extra)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SUBV_THREADS", os.cpu_count())))
    main(int(sys.argv[1]))
