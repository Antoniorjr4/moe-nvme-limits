"""Rachadura 2 e inferencia real em fluxo: roda o NUCLEO INTEIRO sobre o inicio do teste, com estado
persistente (sem reinicio de janela) e memoria associativa de capacidade fixa.
Dois fluxos sobre os mesmos bytes: fluxo 0 recupera por Multi-Index Hashing (e mede, em cada consulta,
o recall contra a forca bruta NA MESMA TABELA); fluxo 1 recupera sempre por forca bruta."""
import os, sys, time, json
import numpy as np
import common
from common import SparseCfg as C, Log, save_json, peak_rss_mb
from int_kernel import Kernel


def main(tag, n_tokens):
    log = Log("kernel_" + tag)
    data = common.load_data()
    stream = data["test"][: n_tokens + 1]
    path = os.path.join(common.OUT_DIR, tag + ".lsp")
    kern = Kernel(path)
    rss_loaded = peak_rss_mb()
    kern.reset(2, backend=["mih", "exact"], measure=True)
    scale = float(1 << C.logit_shift)
    nll = np.zeros(2)
    t0 = time.time()
    for t in range(n_tokens):
        lg = kern.step(np.array([stream[t], stream[t]], dtype=np.uint8)).astype(np.float64) / scale
        lg -= lg.max(1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))          # unico ponto com float: medir a perda
        nll -= lp[:, stream[t + 1]]
        if (t + 1) % 16384 == 0:
            m = kern.mems[0]
            log("t=%6d  bpc mih %.4f  exato %.4f  recall@%d %.4f  tabela %d  despejos %d"
                % (t + 1, nll[0] / (t + 1) / np.log(2), nll[1] / (t + 1) / np.log(2), C.mem_r,
                   m.hit / max(1, m.tot), m.n, m.evictions))
    dt = time.time() - t0
    m = kern.mems[0]
    res = {"tokens_em_fluxo": n_tokens, "bpc_fluxo_mih": float(nll[0] / n_tokens / np.log(2)),
           "bpc_fluxo_forca_bruta": float(nll[1] / n_tokens / np.log(2)),
           "mih_recall_at_%d" % C.mem_r: m.hit / max(1, m.tot), "mih_consultas": m.q,
           "mih_vizinhos_exatos_comparados": m.tot, "mih_candidatos_medios_por_consulta": m.cand / max(1, m.q),
           "tabela_slots": C.mem_slots, "tabela_ocupados_no_fim": m.n, "despejos": m.evictions,
           "passos_por_s_numpy_2_fluxos": n_tokens / dt, "ram_pico_mb_processo_nucleo": peak_rss_mb(),
           "ram_mb_apos_carregar_modelo": rss_loaded,
           "especialistas_ativos_por_passo_frac": C.k / float(C.E)}
    log("RESULTADO", res)
    save_json("kernel_" + tag, res)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
