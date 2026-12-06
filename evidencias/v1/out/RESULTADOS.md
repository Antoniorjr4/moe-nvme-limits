# Resultados

| Metrica | Baseline denso | A: esparso + backprop/STE | B: esparso + vigilia/sono |
|---|---|---|---|
| Bytes em disco | 10659968 | 10649842 | 10649842 |
| Parametros (denso) / pesos virtuais (esparso) | 5329984 | 891551744 | 891551744 |
| Tokens de treino | 1048576 | 1048576 | 1048576 |
| **BPC no teste (janelas de 256, arquivo recarregado)** | 3.2074 | 3.1279 | 4.5869 |
| Treino, tokens/s | 2418 | 364 | 277 |
| Treino, segundos | 434 | 2880 | 3786 |
| RAM de pico no treino (MB) | 1287 | 3877 | 2677 |
| Inferencia PyTorch, tokens/s | 7252 | 1573 | 1546 |
| Nucleo inteiro: logits diferentes do PyTorch | n/a | 0 de 262144 | 0 de 262144 |
| Nucleo inteiro em fluxo: RAM de pico do processo (MB) | n/a | 175 | 175 |
| Nucleo inteiro em fluxo: passos/s (NumPy, 2 fluxos) | n/a | 423 | 402 |
| BPC em fluxo, memoria por MIH | n/a | 3.1953 | 4.6613 |
| BPC em fluxo, memoria por forca bruta | n/a | 3.1956 | 4.6615 |

## Rachadura 1: codebooks (entropia maxima = 6 bits)

| Metrica | A | B |
|---|---|---|
| key / entropia_estatica_bits_min | 5.8786 | 5.9656 |
| key / entropia_estatica_bits_media | 5.9374 | 5.9902 |
| key / entropia_dinamica_bits_min | 5.6949 | 1.7432 |
| key / entropia_dinamica_bits_media | 5.8105 | 3.9223 |
| key / utilizacao_dinamica_min | 1.0000 | 1.0000 |
| key / utilizacao_dinamica_media | 1.0000 | 1.0000 |
| key / palavras_distintas_frac_min | 1.0000 | 1.0000 |
| key / trits_nao_nulos_media | 0.5741 | 0.5752 |
| val / entropia_estatica_bits_min | 5.9047 | 5.6067 |
| val / entropia_estatica_bits_media | 5.9612 | 5.9414 |
| val / entropia_dinamica_bits_min | 4.8395 | 4.8747 |
| val / entropia_dinamica_bits_media | 5.5928 | 5.5508 |
| val / utilizacao_dinamica_min | 1.0000 | 1.0000 |
| val / utilizacao_dinamica_media | 1.0000 | 1.0000 |
| val / palavras_distintas_frac_min | 1.0000 | 1.0000 |
| val / trits_nao_nulos_media | 0.5770 | 0.5774 |
| in / entropia_estatica_bits_min | 5.4053 | 5.7488 |
| in / palavras_distintas_frac_min | 1.0000 | 1.0000 |
| out / entropia_estatica_bits_min | 0.8532 | 4.7166 |
| out / palavras_distintas_frac_min | 1.0000 | 1.0000 |
| roteador / especialistas_usados_frac (por camada) | 0.991, 0.983, 0.998, 0.995 | 0.999, 0.948, 0.978, 0.963 |
| roteador / entropia_uso_bits (por camada) | 9.980, 9.320, 10.221, 10.005 | 9.491, 7.780, 8.516, 7.786 |
| roteador / linhas_que_dispararam_frac (por camada) | 0.578, 0.642, 0.845, 0.783 | 0.571, 0.408, 0.574, 0.431 |
| roteador / entropia maxima (bits) | 11.7313 | 11.7313 |

## Rachadura 2: memoria associativa Multi-Index Hashing vs forca bruta (mesma tabela)

| Metrica | A | B |
|---|---|---|
| tokens_em_fluxo | 131072 | 131072 |
| mih_recall_at_4 | 0.9587 | 0.9803 |
| mih_consultas | 131072 | 131072 |
| mih_vizinhos_exatos_comparados | 524128 | 524128 |
| mih_candidatos_medios_por_consulta | 412.1436 | 853.8614 |
| tabela_slots | 4096 | 4096 |
| tabela_ocupados_no_fim | 4096 | 4096 |
| despejos | 4096 | 4096 |

## Rachadura 3: sono do Experimento B

| Metrica | Valor |
|---|---|
| sonos | 16 |
| trocas_propostas | 5564646 |
| trocas_aceitas | 864853 |
| trocas_rejeitadas | 4699793 |
| grupos_aceitos | 112 |
| grupos_rejeitados | 1382 |
| aloc_aceitas | 442 |
| aloc_rejeitadas | 1734 |
| vies_aceitos | 1 |
| vies_rejeitados | 15 |
| taxa_aceitacao | 0.1554 |
| esquecimento_max_ancora_decisao_bpc | 0.0030 |
| esquecimento_max_ancora_retida_bpc | 0.0070 |
| ancora_retida_final_menos_melhor_bpc | 0.0070 |
| passes forward (tokens, vigilia + sono) | 5967872 |
| gradientes calculados | False |

| Sono | Propostas | Aceitas | Rejeitadas | Replay antes | Replay depois | Ancora decisao | Ancora retida |
|---|---|---|---|---|---|---|---|
| 1 | 323335 | 276265 | 47070 | 8.4429 | 5.4175 | 5.3739 | 5.4699 |
| 2 | 733330 | 92984 | 640346 | 5.4660 | 5.2127 | 5.1545 | 5.2495 |
| 3 | 465454 | 132564 | 332890 | 5.1891 | 4.8566 | 4.9280 | 5.0309 |
| 4 | 386510 | 78688 | 307822 | 5.0500 | 4.8901 | 4.8159 | 4.8881 |
| 5 | 370265 | 18889 | 351376 | 4.8174 | 4.7725 | 4.7904 | 4.8737 |
| 6 | 358550 | 23656 | 334894 | 4.7615 | 4.7202 | 4.7911 | 4.8486 |
| 7 | 345896 | 37820 | 308076 | 4.7621 | 4.7275 | 4.7509 | 4.8381 |
| 8 | 318707 | 8679 | 310028 | 4.8705 | 4.8499 | 4.7489 | 4.8351 |
| 9 | 319212 | 37319 | 281893 | 4.9834 | 4.9119 | 4.7324 | 4.8134 |
| 10 | 306796 | 79035 | 227761 | 4.7796 | 4.6415 | 4.6750 | 4.7277 |
| 11 | 284492 | 19402 | 265090 | 4.5928 | 4.5698 | 4.6596 | 4.7277 |
| 12 | 285265 | 22220 | 263045 | 4.7504 | 4.7331 | 4.6589 | 4.7270 |
| 13 | 280899 | 10707 | 270192 | 4.7116 | 4.6824 | 4.6583 | 4.7301 |
| 14 | 266129 | 10649 | 255480 | 4.6846 | 4.6727 | 4.6345 | 4.7272 |
| 15 | 264768 | 7106 | 257662 | 4.6476 | 4.6338 | 4.6375 | 4.7276 |
| 16 | 255038 | 8870 | 246168 | 4.6192 | 4.6173 | 4.6314 | 4.7340 |

## Referencias e colapso da saida

| Referencia | BPC no teste |
|---|---|
| Unigrama de bytes (contagens do treino inteiro, +1) | 4.6242 |
| Bigrama de bytes (contagens do treino inteiro, +1) | 3.3735 |

| Linhas de saida (codigo PQ completo de 48 bits) | A | B |
|---|---|---|
| bytes que ocorrem no treino | 178 | 178 |
| linhas distintas entre esses bytes | 72 | 170 |
| linhas distintas entre os 64 bytes mais frequentes | 61 | 58 |
| linhas distintas entre os 256 | 72 | 247 |
| entropia por sub-espaco ponderada pela frequencia, min (bits) | 3.3982 | 1.8165 |
| entropia por sub-espaco ponderada pela frequencia, media (bits) | 3.7034 | 2.5068 |
