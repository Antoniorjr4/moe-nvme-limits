# moe-nvme-limits: post-mortem

Projeto encerrado em dezembro de 2026. Objetivo: rodar modelos grandes em hardware doméstico pequeno.
Foram duas tentativas. As duas falharam no que prometiam. Este documento registra o que foi medido,
o que morreu, o que sobreviveu e por quê, para ninguém (inclusive eu) repetir os mesmos erros.

Tudo aqui é medido, salvo quando marcado como estimativa. Os scripts e os resultados brutos estão em
[`evidencias/`](evidencias/).

## Resumo

| Tentativa | Promessa | Resultado medido | Veredito |
|---|---|---|---|
| v1: modelo esparso ternário | ~890 M pesos virtuais em ~10 MB, melhor que um denso do mesmo tamanho | Perde para o denso quando há dados suficientes: 2,76 vs 2,17 BPC | Morta |
| v2.1: motor MoE com especialistas lidos do NVMe | 5x a 10x sobre streaming INT4 ingênuo | Auditoria derrubou para 2,5x a 3,5x; medições derrubaram para ~1,5x a 2x, que é o que caches e filas de I/O já entregam | Morta |

A causa comum: as duas ideias atacavam o número de bytes por peso, e esse número já está perto do
piso útil. Abaixo de 4 bits, cada 10% de bytes a menos custou cerca de 40% a mais de KL.

---

## v1: modelo esparso ternário treinado do zero

**Hipótese.** Um modelo com codebooks ternários, tabelas de consulta e roteamento por distância de
Hamming guardaria ~891 M pesos virtuais em ~10,6 MB e venceria um transformer denso do mesmo tamanho
em disco. Uma segunda aposta: treinar a mesma arquitetura sem gradiente (ciclos de "vigília e sono"
com trocas aceitas ou rejeitadas).

**Protocolo.** WikiText-2 em nível de byte, mesmos lotes na mesma ordem, mesmo tamanho em disco,
avaliação sempre no arquivo recarregado. CPU de 2 núcleos, 8 GB de RAM, sem GPU. Uma semente.

### Números

Rodada curta (1,05 M tokens de treino, ~10,7 MB em disco):

| | Denso | A: esparso + backprop/STE | B: esparso sem gradiente |
|---|---|---|---|
| BPC no teste | 3,207 | **3,128** | 4,587 |
| Treino, tokens/s | 2.418 | 364 | 277 |
| RAM de pico no treino | 1,3 GB | 3,9 GB | 2,7 GB |

Referências: unigrama de bytes 4,624 BPC; bigrama 3,374 BPC.

Teste de saturação (perfil ~24x menor, ~466 KB em disco, 21,6 M tokens, 2x o conjunto de treino):

| | Denso | A |
|---|---|---|
| BPC no teste | **2,167** | 2,763 |
| Treino, tokens/s | 21.130 | 5.413 |
| Diferença A − denso na validação | +0,17 no início | +0,64 no fim |

### O que matou

- **A venceu só onde faltavam dados.** Com 1 M tokens, os dois modelos estão subtreinados e A
  ganha por 0,08 BPC. Com dados de sobra, a diferença inverte e cresce ao longo do treino
  (de +0,17 para +0,64 BPC). Os 891 M pesos virtuais não se comportam como capacidade real.
  O teste não separa limite da representação de dificuldade de otimizar com STE.
- **Treino 4x a 7x mais lento** que o denso, com 2x a 3x mais RAM.
- **B (sem gradiente) não aprendeu.** 4,59 BPC é o nível do unigrama (4,62) e bem pior que o bigrama
  (3,37). Taxa de aceitação das trocas: 15,5%, caindo para ~3% nos últimos sonos.
- **Colapso da camada de saída em A.** Dos 178 bytes que aparecem no treino, só 72 têm linhas de
  saída distintas. Entropia mínima por subespaço da saída: 0,85 bit de 6 possíveis.

### O que sobreviveu

- **Núcleo inteiro exato.** Executar o modelo a partir do arquivo usando só soma, subtração,
  deslocamento, XOR, popcount e tabela deu 0 logits diferentes do PyTorch em 262.144, com 175 MB de
  RAM de pico. Acumulação inteira dá resultado bit a bit reproduzível entre máquinas. Essa lição foi
  levada para a v2.1.

---

## v2.1: motor de inferência MoE com streaming do NVMe

**Mudança de rumo.** Parar de treinar do zero. Pegar modelos MoE abertos já treinados e rodá-los com
os especialistas no SSD, lendo só os que o roteador escolhe a cada token. Alvo declarado: 5x a 10x
sobre o streaming ingênuo em INT4.

### Fase 1: auditoria no papel

A auditoria do projeto derrubou o alvo antes de qualquer código. Conta para o GLM-5.2 (744 B
totais, 40 B ativos, 256 especialistas, top-8) com um SSD PCIe 4.0: 2,5x a 3,5x, de ~0,5 para
~1,4 a 1,8 tok/s. Todos esses números eram estimativas. O próprio documento de projeto trazia duas
faixas diferentes (2,5x a 3,3x no veredito, 2,7x a 3,5x no orçamento), o que já mostrava quão
frouxa era a conta.

Caíram no papel:

- **Codec de entropia (rANS) sobre 2 bits.** Um bom quantizador de 2 bits já tem entropia de
  ~1,91 bit. Ganho máximo ~5%, não os 33% supostos.
- **Adaptadores residentes por especialista.** Posto 8 custaria 3,7 GB de RAM no GLM-5.2 e 13 GB
  num modelo maior. Essa RAM rende mais como cache.
- **Especulação multi-token com disco como gargalo.** A união de especialistas cresce quase linear
  com o número de rascunhos.
- **Layout por co-ativação para fugir de IOPS.** Um especialista tem megabytes; IOPS não é gargalo.

Também ficou claro que boa parte das ideias já tinha trabalho publicado (PagedMoE, SpecFit,
AcceptMoE, compensação de baixo posto). O diferencial restante era alocar bits por especialista
conforme o tráfego esperado de SSD.

### Fase 2: medições (Milestone 1 e MB5)

Modelo de teste: OLMoE-1B-7B (16 camadas, 64 especialistas, top-8), referência BF16 com PPL 6,98
no WikiText. KL contra BF16 em 16 sequências de 1.024 tokens por domínio (wiki, código, português).
Medições de modelo feitas em CPU na nuvem. I/O medido num notebook com NVMe PCIe 3.0.

| Ideia | Teste | Número decisivo | Corte | Veredito |
|---|---|---|---|---|
| Base universal de 2 bits + refinamento | MB1 | Melhor variante: KL 4,2x a 7,7x o do INT4 ingênuo; PPL wiki 8,46 (+21% sobre BF16) | Morte se > 3x | **Morta** |
| Adaptadores residentes, posto 8 | MB1 | KL cai 0,8% usando 59 MB | Fica se cortar ≥ 25% | **Morta** |
| Compensador de baixo posto no disco | MB1 | KL cai 5% por +3% de bytes | — | **Morta** (não paga) |
| Codec de entropia | MB2 | Entropia medida 1,911 bit (2 bits) e 3,75 bits (INT4): ganho de 4,5% a 6% | Ganho ≥ 10% | **Morta** |
| Leitura NVMe com rastro real de faltas | MB2 | 1,82 GB/s com fila 32 = 98% do sequencial; sem fila cai para ~0,86 GB/s | ≥ 80% | Aprovada |
| Pular a cauda do gate (τ₂ = 0,9) | MB1 | −13,5% de especialistas lidos, KL +3% a 5% em 2 bits | — | Aprovada em 2 bits; cara em 3 a 4 bits (+37% de KL no MB5) |
| Roteador sombra (gate real da camada L+1 sobre o estado de L) | MB3 | recall@8 de 75% a 78%; top-1 ~95% | Aprova ≥ 85%, morte < 70% | Zona intermediária |
| Especulação no caminho do disco | MB4 | Ganho em bytes com cache: no máximo 1,02 | Aprova ≥ 1,25 | **Morta** |
| Especulação com o modelo na RAM | MB4 | 1,70 em código (M = 8); ~1,05 em texto | > 1 | Só para código |
| Kernel LUT vs desempacotar | MB2 | 1,23x a 1,51x mais rápido só na CPU da nuvem; no notebook a política do Windows bloqueou executáveis novos | ≥ 1,2x | Não medido no alvo |
| Bits 3 a 4 alocados pelo tráfego de SSD | MB5 | 0,83x os bytes do INT4 com KL 2,7x maior em código | KL ≤ 1,5x lendo ≤ 0,75x | **Morta** |

MB1, qualidade por variante (MB por token = bytes de especialistas lidos sem cache):

| Variante | KL wiki | KL código | KL pt | PPL wiki | MB/token |
|---|---|---|---|---|---|
| INT4 ingênuo, grupos de 64 | 0,047 | 0,021 | 0,041 | 7,28 | 453 |
| Só base de 2 bits (Hadamard + GPTQ) | 0,373 | 0,362 | 0,582 | 10,08 | 227 |
| Base + refino do top-1 | 0,252 | 0,217 | 0,316 | 8,96 | 252 |
| Base + refino do top-2 | 0,196 | 0,163 | 0,226 | 8,46 | 277 |

MB5, bits entre 3 e 4 (cache LRU de 25%, alocação calibrada só com WikiText):

| Variante | KL wiki | KL código | KL pt | MB do SSD/token | Bytes vs INT4 |
|---|---|---|---|---|---|
| INT4 ingênuo | 0,046 | 0,021 | 0,041 | 198 | 1,00 |
| GPTQ 4 bits + Hadamard | **0,030** | 0,021 | **0,034** | 187 | **0,94** |
| 50% em 4 bits, por importância | 0,055 | 0,062 | 0,062 | 164 | 0,83 |
| 50% em 4 bits, por tráfego (a ideia "original") | 0,051 | 0,057 | 0,060 | 164 | 0,83 |
| GPTQ 3 bits em tudo | 0,107 | 0,082 | 0,121 | 143 | 0,72 |

### O que matou

- **A premissa de 2 bits.** Todo o ganho projetado dependia de ler metade dos bytes do INT4 sem
  perder qualidade. No OLMoE, 2 bits custa 4x a 8x o erro do INT4, e nenhum complemento barato
  (refino, compensador, adaptador) fecha essa diferença.
- **A ideia original rende pouco.** Alocar bits pelo tráfego de SSD vence a alocação por importância,
  mas só por 4% a 11% de KL a bytes iguais, o equivalente a 2% a 4% de bytes. Não sustenta um projeto.
- **Os bytes param de cair antes da qualidade.** O GPTQ de 4 bits com rotação, uma técnica conhecida,
  já entrega −6% de bytes com menos erro que o INT4 ingênuo. Daí para baixo a curva é íngreme.
- **Previsão final rebaixada.** Com esses números, o ganho no GLM-5.2 cai de 2,7x a 3,5x para algo
  perto de 1,5x a 2x, e quase todo ele viria de cache na RAM, fila do NVMe e prefetch. Isso é
  engenharia de sistemas já feita por outros, não uma contribuição nova.

### O que sobreviveu (e pode ser reaproveitado)

- **Fila profunda no NVMe vale mais que previsão.** Sem fila, cada camada tem ~3,3 faltas e a banda
  cai à metade. Com fila de 32, o rastro real lê a 98% do sequencial. Prefetch vale pela
  profundidade de fila, não pelo acerto.
- **Roteador sombra sem parâmetros.** O gate real da camada seguinte, aplicado ao estado antes da
  atenção, acerta ~95% do top-1 e ~78% do top-8, sem treino. A camada 0→1 é ruim (38%); da camada 6
  em diante passa de 84%.
- **GPTQ 4 bits + Hadamard como referência** para qualquer comparação futura, no lugar do INT4 ingênuo.
- **Especulação só faz sentido com o modelo inteiro na RAM e em código** (aceitação 0,87, reuso de
  especialistas entre tokens vizinhos ρ ≈ 0,45 contra 0,125 sob independência).

---

## Erros de processo

1. **Prometer antes de medir.** A v2.1 publicou faixas de ganho (5x a 10x, depois 2,7x a 3,5x)
   construídas sobre taxas de acerto de cache e custos de quantização estimados. O primeiro
   micro-benchmark derrubou a premissa central. O Milestone 1 deveria ter vindo antes do documento
   de projeto, não depois.
2. **Testar a ideia nova por último.** A alocação por tráfego, o único diferencial, só foi medida no
   MB5. Se tivesse sido o primeiro teste, o projeto teria morrido dias antes.
3. **Uma semente, um modelo pequeno.** A v1 usou uma única semente. A v2.1 mediu qualidade só no
   OLMoE, cujos especialistas são pequenos (d_ff = 1.024) e mais difíceis de quantizar. Modelos
   maiores costumam tolerar menos bits, então o resultado de 3 a 4 bits pode ser melhor no
   Qwen3-30B. Esse teste não foi feito.
4. **Calibração só em inglês da Wikipédia.** Na v2.1, os especialistas de código ficaram em 3 bits
   e o KL em código foi o pior. Parte da derrota do MB5 pode ser calibração ruim, não limite do método.

## O que ficou em aberto

- MB5 no Qwen3-30B-A3B (~60 GB, só Python) para ver se especialistas maiores salvam 3 a 4 bits.
- Kernel LUT vs desempacotar numa CPU sem VNNI, onde a teoria dizia que o LUT ganharia.
- Qualquer medição no GLM-5.2. Todos os números para ele são projeções.

Nenhum desses testes, mesmo positivo, devolve o projeto ao alvo original. No melhor caso ele vira um
motor de streaming bem afinado com ganho de ~2x, sem diferencial claro sobre o que já existe.

---

## Evidências

| Pasta | Conteúdo |
|---|---|
| [`evidencias/v1/`](evidencias/v1/) | Código do protótipo v1, logs, JSONs e tabelas (`out/RESULTADOS.md`, `out_small/RESULTADOS_SATURACAO.md`, condições em `out/CONDICOES.md`). Os modelos treinados (~32 MB) não estão no repositório. |
| [`evidencias/v2.1/`](evidencias/v2.1/) | Scripts do Milestone 1 e do MB5 (`evalq.py` = MB1, `mb3.py`, `mb4.py`, `mb5.py`, quantizadores em `quant.py` e `quant3.py`, forward camada a camada em `lib.py`) |
| [`evidencias/v2.1/resultados/`](evidencias/v2.1/resultados/) | JSONs brutos de MB1, MB3, MB4 e MB5 |
| [`evidencias/v2.1/mb2/`](evidencias/v2.1/mb2/) | Fontes do benchmark de I/O e dos kernels. Os números do MB2 citados acima vêm de execuções locais cujos logs não estão aqui. |

Os scripts da v2.1 esperam o OLMoE-1B-7B em `models/olmoe` e os passes de referência BF16 gerados
por `ref.py`. Não são um pacote pronto; servem para conferir como cada número foi obtido.
