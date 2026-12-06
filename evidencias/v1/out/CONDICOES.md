# Condicoes da execucao incluida neste pacote

- Maquina: 2 nucleos x86-64 (Xeon 2,3 GHz), 8 GB de RAM, sem GPU. PyTorch 2.15, NumPy 2.5, Python 3.13.
- Orcamento: 1.048.576 tokens de treino por execucao (512 passos de 2048 tokens, ~10% de uma epoca do
  WikiText-2), 131.072 tokens em fluxo. Uma unica semente (20261203). Nenhum hiperparametro foi ajustado
  depois de ver resultados de teste.
- O baseline denso rodou com 1 thread, em paralelo com o inicio do Experimento A.
- A e B rodaram ao mesmo tempo, 1 thread cada; as taxas de tokens/s sao, portanto, pessimistas
  (A sozinho com 2 threads fez ~730 tokens/s num teste curto).
- A rodou com SUBV_LATENT_MMAP=1 por causa dos 8 GB de RAM. Uma primeira tentativa de A foi morta por
  falta de memoria ao rodar junto com B e foi relancada do zero com a mesma configuracao.
- BPC em fluxo (131.072 primeiros bytes do teste) e BPC no teste inteiro em janelas nao sao comparaveis
  entre si: sao subconjuntos e regimes de estado diferentes.

## Teste de saturacao (out_small/)

- Mesma maquina. Denso com 1 thread; A com 2 threads, sozinho.
- A foi lancado primeiro junto com o denso, ficou travado por disputa de CPU e foi interrompido e
  relancado do zero, sozinho, com a mesma configuracao. O denso rodou os primeiros ~7 minutos com essa disputa.
