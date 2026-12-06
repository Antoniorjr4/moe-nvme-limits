# Teste de saturacao (perfil reduzido)

| Metrica | Denso | A: esparso + backprop/STE |
|---|---|---|
| Bytes em disco | 465664 | 465523 |
| Parametros / pesos virtuais | 232832 | 35717120 |
| Tokens de treino | 21594112 | 21594112 |
| **BPC no teste inteiro (arquivo recarregado)** | 2.1668 | 2.7628 |
| BPC em 256 janelas do treino | 2.3078 | 2.9315 |
| Treino, tokens/s | 21130 | 5413 |
| RAM de pico no treino (MB) | 915 | 2301 |
| Nucleo inteiro: logits diferentes do PyTorch | n/a | 0 de 262144 |

## Curva de validacao (128 janelas, mesmos pontos)

| Tokens vistos | Denso | A | A - Denso |
|---|---|---|---|
| 1343488 | 3.4677 | 3.6367 | +0.1689 |
| 2686976 | 3.2910 | 3.3842 | +0.0932 |
| 4030464 | 3.1632 | 3.3619 | +0.1988 |
| 5373952 | 2.9732 | 3.1787 | +0.2055 |
| 6717440 | 2.7978 | 3.0795 | +0.2817 |
| 8060928 | 2.6817 | 3.0837 | +0.4020 |
| 9404416 | 2.5593 | 3.0188 | +0.4595 |
| 10747904 | 2.4988 | 2.9929 | +0.4941 |
| 12091392 | 2.4104 | 3.0187 | +0.6083 |
| 13434880 | 2.3586 | 2.9807 | +0.6220 |
| 14778368 | 2.3090 | 2.8766 | +0.5676 |
| 16121856 | 2.2540 | 2.8512 | +0.5972 |
| 17465344 | 2.2331 | 2.8067 | +0.5736 |
| 18808832 | 2.2119 | 2.8724 | +0.6606 |
| 20152320 | 2.1905 | 2.7753 | +0.5848 |
| 21495808 | 2.1861 | 2.8212 | +0.6351 |

Denso: ganho de validacao no ultimo quarto do treino = 0.0679 BPC (de 2.2540 para 2.1861).

A: ganho de validacao no ultimo quarto do treino = 0.0300 BPC (de 2.8512 para 2.8212).

## Codebooks e roteador de A (entropia maxima dos indices = 6 bits)

| Metrica | Valor |
|---|---|
| key / entropia_estatica_bits_min | 5.1339 |
| key / entropia_dinamica_bits_min | 5.4931 |
| key / entropia_dinamica_bits_media | 5.6348 |
| key / palavras_distintas_frac_min | 1.0000 |
| val / entropia_estatica_bits_min | 4.5292 |
| val / entropia_dinamica_bits_min | 4.9908 |
| val / entropia_dinamica_bits_media | 5.1801 |
| val / palavras_distintas_frac_min | 1.0000 |
| in / entropia_estatica_bits_min | 5.1398 |
| out / entropia_estatica_bits_min | 1.9797 |
| roteador / especialistas_usados_frac (por camada) | 0.953, 0.997 |
| roteador / entropia_uso_bits (por camada) | 8.458, 8.577 |
| roteador / linhas_que_dispararam_frac (por camada) | 0.574, 0.887 |
| roteador / entropia maxima (bits) | 10.0848 |
