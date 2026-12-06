"""Junta out/*.json numa tabela unica (stdout e out/RESULTADOS.md)."""
import os, json
import common


def load(name):
    p = os.path.join(common.OUT_DIR, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=4):
    return "-" if x is None else (("%." + str(nd) + "f") % x if isinstance(x, float) else str(x))


def main():
    d, a, b = load("dense"), load("exp_a"), load("exp_b")
    ka, kb = load("kernel_exp_a"), load("kernel_exp_b")
    L = []
    L.append("# Resultados\n")
    L.append("| Metrica | Baseline denso | A: esparso + backprop/STE | B: esparso + vigilia/sono |")
    L.append("|---|---|---|---|")

    def row(label, fd, fa, fb):
        L.append("| %s | %s | %s | %s |" % (label, fd, fa, fb))

    g = lambda r, k, nd=4: f(r.get(k), nd) if r else "-"
    row("Bytes em disco", g(d, "bytes_em_disco"), g(a, "bytes_em_disco"), g(b, "bytes_em_disco"))
    row("Parametros (denso) / pesos virtuais (esparso)", g(d, "parametros"), g(a, "pesos_virtuais"), g(b, "pesos_virtuais"))
    row("Tokens de treino", g(d, "tokens_de_treino"), g(a, "tokens_de_treino"), g(b, "tokens_de_treino"))
    row("**BPC no teste (janelas de 256, arquivo recarregado)**", g(d, "test_bpc"), g(a, "test_bpc"), g(b, "test_bpc"))
    row("Treino, tokens/s", g(d, "treino_tok_por_s", 0), g(a, "treino_tok_por_s", 0), g(b, "treino_tok_por_s", 0))
    row("Treino, segundos", g(d, "treino_segundos", 0), g(a, "treino_segundos", 0), g(b, "treino_segundos", 0))
    row("RAM de pico no treino (MB)", g(d, "ram_pico_mb", 0), g(a, "ram_pico_treino_mb", 0), g(b, "ram_pico_treino_mb", 0))
    row("Inferencia PyTorch, tokens/s", g(d, "inferencia_tok_por_s", 0), g(a, "inferencia_pytorch_tok_por_s", 0),
        g(b, "inferencia_pytorch_tok_por_s", 0))
    row("Nucleo inteiro: logits diferentes do PyTorch", "n/a",
        "%s de %s" % (g(a, "nucleo_inteiro_logits_diferentes"), g(a, "nucleo_inteiro_logits_comparados")),
        "%s de %s" % (g(b, "nucleo_inteiro_logits_diferentes"), g(b, "nucleo_inteiro_logits_comparados")))
    row("Nucleo inteiro em fluxo: RAM de pico do processo (MB)", "n/a", g(ka, "ram_pico_mb_processo_nucleo", 0),
        g(kb, "ram_pico_mb_processo_nucleo", 0))
    row("Nucleo inteiro em fluxo: passos/s (NumPy, 2 fluxos)", "n/a", g(ka, "passos_por_s_numpy_2_fluxos", 0),
        g(kb, "passos_por_s_numpy_2_fluxos", 0))
    row("BPC em fluxo, memoria por MIH", "n/a", g(ka, "bpc_fluxo_mih"), g(kb, "bpc_fluxo_mih"))
    row("BPC em fluxo, memoria por forca bruta", "n/a", g(ka, "bpc_fluxo_forca_bruta"), g(kb, "bpc_fluxo_forca_bruta"))
    L.append("\n## Rachadura 1: codebooks (entropia maxima = 6 bits)\n")
    L.append("| Metrica | A | B |")
    L.append("|---|---|---|")
    for fam in ("key", "val"):
        for k in ("entropia_estatica_bits_min", "entropia_estatica_bits_media", "entropia_dinamica_bits_min",
                  "entropia_dinamica_bits_media", "utilizacao_dinamica_min", "utilizacao_dinamica_media",
                  "palavras_distintas_frac_min", "trits_nao_nulos_media"):
            L.append("| %s / %s | %s | %s |" % (fam, k, f(a["codebooks"][fam][k]) if a else "-",
                                               f(b["codebooks"][fam][k]) if b else "-"))
    for fam in ("in", "out"):
        for k in ("entropia_estatica_bits_min", "palavras_distintas_frac_min"):
            L.append("| %s / %s | %s | %s |" % (fam, k, f(a["codebooks"][fam][k]) if a else "-",
                                               f(b["codebooks"][fam][k]) if b else "-"))
    for k in ("especialistas_usados_frac", "entropia_uso_bits", "linhas_que_dispararam_frac"):
        fmt = lambda r: ", ".join("%.3f" % v for v in r["codebooks"]["roteador"][k]) if r else "-"
        L.append("| roteador / %s (por camada) | %s | %s |" % (k, fmt(a), fmt(b)))
    L.append("| roteador / entropia maxima (bits) | %s | %s |" % (f(a["codebooks"]["roteador"]["entropia_maxima_bits"]) if a else "-",
                                                                f(b["codebooks"]["roteador"]["entropia_maxima_bits"]) if b else "-"))
    L.append("\n## Rachadura 2: memoria associativa Multi-Index Hashing vs forca bruta (mesma tabela)\n")
    L.append("| Metrica | A | B |")
    L.append("|---|---|---|")
    if ka or kb:
        keys = [k for k in (ka or kb).keys() if k.startswith("mih_") or k in ("tabela_slots", "tabela_ocupados_no_fim", "despejos", "tokens_em_fluxo")]
        for k in keys:
            L.append("| %s | %s | %s |" % (k, g(ka, k), g(kb, k)))
    L.append("\n## Rachadura 3: sono do Experimento B\n")
    if b:
        L.append("| Metrica | Valor |")
        L.append("|---|---|")
        for k, v in b["sono"].items():
            L.append("| %s | %s |" % (k, f(v)))
        L.append("| passes forward (tokens, vigilia + sono) | %s |" % b["passes_forward_tokens_total"])
        L.append("| gradientes calculados | %s |" % b["gradientes_calculados"])
        L.append("\n| Sono | Propostas | Aceitas | Rejeitadas | Replay antes | Replay depois | Ancora decisao | Ancora retida |")
        L.append("|---|---|---|---|---|---|---|---|")
        for i, h in enumerate(b["historico_sono"]):
            L.append("| %d | %d | %d | %d | %.4f | %.4f | %.4f | %.4f |" % (i + 1, h["propostas"], h["aceitas"], h["rejeitadas"],
                     h["replay_antes_bpc"], h["replay_depois_bpc"], h["ancora_decisao_bpc"], h["ancora_retida_bpc"]))
    L.append("\n## Referencias e colapso da saida\n")
    import numpy as np
    from fileformat import read_file
    data = common.load_data()
    tr, te = data["train"].astype(np.int64), data["test"].astype(np.int64)
    uni = np.bincount(tr, minlength=256) + 1.0
    bi = np.bincount(tr[:-1] * 256 + tr[1:], minlength=65536).reshape(256, 256) + 1.0
    L.append("| Referencia | BPC no teste |")
    L.append("|---|---|")
    L.append("| Unigrama de bytes (contagens do treino inteiro, +1) | %.4f |" % float(-np.log2(uni[te] / uni.sum()).mean()))
    L.append("| Bigrama de bytes (contagens do treino inteiro, +1) | %.4f |" % float(-np.log2(bi[te[:-1], te[1:]] / bi.sum(1)[te[:-1]]).mean()))
    freq = np.bincount(tr, minlength=256).astype(np.float64)
    L.append("\n| Linhas de saida (codigo PQ completo de 48 bits) | A | B |")
    L.append("|---|---|---|")
    cells = {}
    for tag in ("exp_a", "exp_b"):
        p = os.path.join(common.OUT_DIR, tag + ".lsp")
        if not os.path.exists(p):
            continue
        oi = read_file(p)["out_idx"]
        seen = np.flatnonzero(freq > 0)
        top = np.argsort(-freq)[:64]
        went = []
        for m in range(oi.shape[1]):
            went.append(common.entropy_bits(np.bincount(oi[:, m], weights=freq, minlength=64)))
        cells[tag] = (len(seen), len({tuple(r) for r in oi[seen]}), len({tuple(r) for r in oi[top]}),
                      len({tuple(r) for r in oi}), min(went), float(np.mean(went)))
    names = ("bytes que ocorrem no treino", "linhas distintas entre esses bytes", "linhas distintas entre os 64 bytes mais frequentes",
             "linhas distintas entre os 256", "entropia por sub-espaco ponderada pela frequencia, min (bits)",
             "entropia por sub-espaco ponderada pela frequencia, media (bits)")
    for i, nm in enumerate(names):
        L.append("| %s | %s | %s |" % (nm, f(cells["exp_a"][i]) if "exp_a" in cells else "-", f(cells["exp_b"][i]) if "exp_b" in cells else "-"))
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(common.OUT_DIR, "RESULTADOS.md"), "w").write(txt)


if __name__ == "__main__":
    main()
