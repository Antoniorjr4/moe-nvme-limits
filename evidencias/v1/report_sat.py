"""Relatorio do teste de saturacao (SUBV_CFG=small): denso vs Experimento A, mesmo disco, mesmos tokens.
Uso:  SUBV_CFG=small python3 report_sat.py"""
import os, json
import common


def main():
    ld = lambda n: json.load(open(os.path.join(common.OUT_DIR, n + ".json")))
    d, a = ld("dense"), ld("exp_a")
    L = ["# Teste de saturacao (perfil reduzido)\n"]
    L.append("| Metrica | Denso | A: esparso + backprop/STE |")
    L.append("|---|---|---|")
    L.append("| Bytes em disco | %d | %d |" % (d["bytes_em_disco"], a["bytes_em_disco"]))
    L.append("| Parametros / pesos virtuais | %d | %d |" % (d["parametros"], a["pesos_virtuais"]))
    L.append("| Tokens de treino | %d | %d |" % (d["tokens_de_treino"], a["tokens_de_treino"]))
    L.append("| **BPC no teste inteiro (arquivo recarregado)** | %.4f | %.4f |" % (d["test_bpc"], a["test_bpc"]))
    L.append("| BPC em 256 janelas do treino | %.4f | %.4f |" % (d["treino_bpc_amostra"], a["treino_bpc_amostra"]))
    L.append("| Treino, tokens/s | %.0f | %.0f |" % (d["treino_tok_por_s"], a["treino_tok_por_s"]))
    L.append("| RAM de pico no treino (MB) | %.0f | %.0f |" % (d["ram_pico_mb"], a["ram_pico_treino_mb"]))
    L.append("| Nucleo inteiro: logits diferentes do PyTorch | n/a | %d de %d |"
             % (a["nucleo_inteiro_logits_diferentes"], a["nucleo_inteiro_logits_comparados"]))
    L.append("\n## Curva de validacao (%d janelas, mesmos pontos)\n" % common.CURVE_WINDOWS)
    L.append("| Tokens vistos | Denso | A | A - Denso |")
    L.append("|---|---|---|---|")
    for (t1, v1), (t2, v2) in zip(d["curva_valid"], a["curva_valid"]):
        assert t1 == t2
        L.append("| %d | %.4f | %.4f | %+.4f |" % (t1, v1, v2, v2 - v1))
    for name, r in (("Denso", d), ("A", a)):
        c = r["curva_valid"]
        q = c[len(c) - 1 - len(c) // 4]
        L.append("\n%s: ganho de validacao no ultimo quarto do treino = %.4f BPC (de %.4f para %.4f)."
                 % (name, q[1] - c[-1][1], q[1], c[-1][1]))
    cb = a["codebooks"]
    L.append("\n## Codebooks e roteador de A (entropia maxima dos indices = 6 bits)\n")
    L.append("| Metrica | Valor |")
    L.append("|---|---|")
    for fam in ("key", "val"):
        for k in ("entropia_estatica_bits_min", "entropia_dinamica_bits_min", "entropia_dinamica_bits_media", "palavras_distintas_frac_min"):
            L.append("| %s / %s | %.4f |" % (fam, k, cb[fam][k]))
    for fam in ("in", "out"):
        L.append("| %s / entropia_estatica_bits_min | %.4f |" % (fam, cb[fam]["entropia_estatica_bits_min"]))
    for k in ("especialistas_usados_frac", "entropia_uso_bits", "linhas_que_dispararam_frac"):
        L.append("| roteador / %s (por camada) | %s |" % (k, ", ".join("%.3f" % v for v in cb["roteador"][k])))
    L.append("| roteador / entropia maxima (bits) | %.4f |" % cb["roteador"]["entropia_maxima_bits"])
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(common.OUT_DIR, "RESULTADOS_SATURACAO.md"), "w").write(txt)


if __name__ == "__main__":
    main()
