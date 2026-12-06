# Prototipo 1/1000 — Subversao Assimetrica

Benchmark de tres execucoes sobre o mesmo dataset real, com o mesmo orcamento de tokens e o
mesmo tamanho em disco (~10,7 MB), isolando as duas apostas:

| Execucao | O que testa | Arquivo |
|---|---|---|
| Baseline | Transformer denso padrao (GPT pre-LN, FP16 em disco) | `train_dense.py` |
| Experimento A | Aposta 1: representacao esparsa (codebook ternario + LUT + roteamento Hamming) treinada com backprop/STE | `train_a.py` |
| Experimento B | Aposta 2: a MESMA arquitetura, treinada so com Vigilia/Sono, sem nenhum gradiente | `train_b.py` |

## Como rodar

```
pip install torch numpy          # numpy >= 2.0 (np.bitwise_count)
python3 run_all.py               # 1.048.576 tokens de treino, 131.072 tokens em fluxo
python3 run_all.py 8388608       # orcamento maior
```

O dataset (WikiText-2, repositorio pytorch/examples, lido em nivel de byte) e baixado para
`data/` e conferido por SHA-256. Resultados em `out/`: um `.log` e um `.json` por execucao e
`RESULTADOS.md`. Variavel `SUBV_THREADS` limita as threads do PyTorch.

RAM necessaria: ~4,5 GB (o pico e o treino do Experimento A). CPU comum, sem GPU.
Com pouca RAM, `SUBV_LATENT_MMAP=1` guarda os latentes de treino de A em arquivo mapeado em `out/`.

A pasta `out/` deste pacote traz os logs e resultados da execucao feita em 2026-12-03
(ver `out/CONDICOES.md`). Rodar de novo sobrescreve esses arquivos.

## Teste de saturacao (perfil reduzido)

`python3 run_sat.py` treina o denso e o Experimento A num perfil ~24x menor (`SUBV_CFG=small`:
d = 256, 4 sub-espacos, 2 camadas, 1086 especialistas por camada, 32 pares, 4 ativos = 0,37%;
denso com d = 64 e 4 camadas), ambos com ~466 KB em disco, por 21.594.112 tokens (2x o tamanho
do treino, lotes de 32 janelas). Nesse regime os dados superam em muito a capacidade dos dois
modelos. Resultados em `out_small/` (`RESULTADOS_SATURACAO.md`), com curva de validacao nos
mesmos 16 pontos para os dois. Limites: uma semente, hiperparametros sem ajuste, o esparso tem
2 camadas contra 4 do denso, e o teste nao separa capacidade da representacao de dificuldade de
otimizacao por STE.

## Garantias do protocolo

- **Mesmos dados**: as tres execucoes consomem exatamente os mesmos lotes, na mesma ordem
  (`common.train_batches`, semente fixa). Lote = 8 janelas de 256 bytes.
- **Mesmo disco**: o que e avaliado e sempre o arquivo recarregado do disco
  (`dense.fp16`, `exp_a.lsp`, `exp_b.lsp`); o tamanho informado e `os.path.getsize`.
- **Mesmo teste**: todas as janelas de 256 bytes, sem sobreposicao, do conjunto de teste inteiro;
  todas as posicoes contam (inclusive as de pouco contexto).
- **Sem multiplicacao densa disfarcada**: `int_kernel.py` executa o modelo esparso a partir do
  arquivo usando apenas soma, subtracao, deslocamento, comparacao, XOR, popcount e consulta a
  tabela. `check_kernel.py` (1) varre os tokens do fonte e falha se houver `* / // @ %` ou funcoes
  de produto, e (2) compara os logits do nucleo com os do forward PyTorch: tem de ser 0 diferencas.
- **Isolamento das apostas**: A e B usam a mesma classe `SparseModel`, a mesma inicializacao e o
  mesmo forward. B roda com `torch.set_grad_enabled(False)` no processo inteiro.

## Onde ha produto no forward PyTorch

`SparseModel.table` (einsum de um codebook ternario com o estado inteiro) e a decodificacao do
histograma de valores. Sao produtos trit x inteiro, 32.768 por tabela, independentes do numero
de especialistas; no nucleo inteiro viram soma/subtracao mascarada. O acesso aos 891 milhoes de
pesos virtuais e sempre por LUT (`torch.gather` sobre indices de 6 bits) e o roteamento e
XOR + popcount sobre uint64 (`sparse_model.route`).

## Instrumentacao

- **Rachadura 1 (colapso dos codebooks)**: entropia e utilizacao dos indices, estatica (todos os
  indices do arquivo) e dinamica (palavras usadas pelas linhas que dispararam no teste); palavras
  distintas por sub-espaco; uso e entropia do roteador; fracao de linhas que dispararam.
- **Rachadura 2 (MIH)**: `kernel_eval.py` roda o nucleo inteiro em fluxo com tabela persistente de
  4096 slots e despejo. Cada consulta MIH e comparada com a forca bruta na mesma tabela
  (recall@4); um segundo fluxo usa sempre a forca bruta, o que da a diferenca de BPC.
- **Rachadura 3 (sono de B)**: trocas propostas, aceitas e rejeitadas por sono; BPC na ancora
  de decisao (8 janelas, usada no criterio de aceite) e na ancora retida (56 janelas das primeiras
  vistas, nunca usadas em decisao); maior piora registrada.

## Desvios em relacao aos Blocos 1-4 (todos deliberados)

1. **Codebooks**: sub-vetores de 64 trits com indice de 6 bits (0,094 bit/peso) em vez de 128 trits
   com 11 bits (0,086). Com K = 2048 nesta escala os codebooks seriam maiores que o modelo.
2. **Dimensoes**: d = 512, 4 camadas, 3400 especialistas por camada, 64 pares por especialista,
   8 ativos por camada (0,235%), 4 chaves disparam por especialista.
3. **Assinatura de 64 bits** (nao 256); MIH com 8 pedacos de 8 bits (nao 16 de 16).
4. **Integradores**: 4 por camada (janelas 1, 2, 4, 16), aplicados a entrada da camada. Cada um e
   ligado ao estado por uma permutacao com sinais fixos. Isso nao estava no Bloco 3: sem a
   ligacao, a soma dos integradores perde a ordem dos tokens.
5. **Memoria associativa** em uma camada. No treino e no teste em janelas ela e local a janela
   (ate 16 escritas) com busca exata; MIH, tabela persistente e despejo so existem no nucleo em
   fluxo. O valor guardado e o codigo PQ de z e e constante no backprop.
6. **Fora do prototipo**: laco de raciocinio recursivo (R = 1) e todo o Bloco 2 (NVMe, prefetch):
   10,7 MB cabem na RAM, entao streaming nao e testado aqui.
7. **Experimento A**: cada linha tem um acumulador latente de 512 floats so no treino (float16,
   ~1,8 GB), atualizado com passo normalizado por linha em vez de Adam. Por isso a RAM de treino
   de A e alta; ela nao diz nada sobre o Bloco 4.
8. **Experimento B**: projecao de erro B_l = identidade (via residual), nao ternaria aleatoria;
   codebooks fixos; contadores densos em vez de tabela hash; verificacao em grupos (4 quantis de
   pressao por tabela e camada, uma bissecao), nao troca a troca; a ancora sao as primeiras
   janelas vistas do mesmo corpus, nao outro dominio.
9. **Float**: softmax final apenas para medir a perda.
10. **Baseline em FP16** (5,33 M de parametros), o caso mais forte para o denso no mesmo disco.

## O que este benchmark nao responde

- Com orcamentos pequenos de tokens nenhum dos modelos esgota a capacidade de 10,7 MB. O teste
  compara eficiencia de aprendizado no mesmo disco, nao o limite de informacao de 0,09 bit/peso.
  Para isso e preciso treinar ate o denso saturar (muitas epocas).
- A velocidade do nucleo NumPy nao representa uma implementacao SIMD.
- Os treinos em float (denso e A) nao sao bit a bit reprodutiveis entre maquinas ou numeros de
  threads diferentes; a semente fixa garante dados e inicializacao identicos.
