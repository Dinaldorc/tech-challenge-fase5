# Model card — risco_acompanhamento

> Preencher com os resultados reais após rodar os notebooks 01–03.

## Objetivo
Sinalizar estudantes que **talvez** precisem de acompanhamento adicional no próximo ciclo, para apoiar a
investigação da equipe pedagógica. Não substitui avaliação humana.

## Definição do problema (Requisito 1)
| Item | Definição |
|---|---|
| Unidade de análise | estudante-ano |
| População | estudantes avaliados no ano *t* que também aparecem no ano *t+1* |
| Momento da previsão | após o fechamento dos indicadores do ano *t* |
| Variável-alvo | _a confirmar após EDA_ (`config.TARGET_STRATEGY`) |
| Features | indicadores do ano *t* (INDE, IAA, IEG, IPS, IPP, IDA, IPV, IAN), fase, idade, anos na PM, defasagem |
| Excluídas | nome, RA, gênero, instituição, turma, avaliadores, recomendações (identificadores, sensíveis ou pós-fato) |

## Dados
- Anos: _preencher_ · Registros: _preencher_ · Prevalência do alvo: _preencher_
- Perda por ausência em *t+1*: _preencher_ (possível viés de evasão)

## Validação
- Treino: pares com origem em _anos_ · Teste: origem em _ano_
- Seleção de modelo e limiar: CV de 5 folds agrupada por estudante, só no treino

## Resultados
| Modelo | PR-AUC | ROC-AUC | Recall | Precisão | F1 | Brier |
|---|---|---|---|---|---|---|
| baseline_prior | | | | | | |
| baseline_inde | | | | | | |
| candidato | | | | | | |

## Quality gate (definido antes do treino — `src/config.py`)
| Critério | Limite | Resultado |
|---|---|---|
| Ganho de PR-AUC sobre o melhor baseline | ≥ 0,02 | |
| Recall no limiar | ≥ 0,60 | |
| Precisão no limiar | ≥ 0,30 | |
| Brier | ≤ 0,25 | |

**Decisão:** _promovido / rejeitado_ — justificativa.

## Limiar e custo dos erros
- **Falso negativo:** estudante que precisava de apoio não é sinalizado → custo maior.
- **Falso positivo:** equipe revisa um caso sem necessidade → custo de tempo.
- O limiar é o maior valor que mantém recall ≥ 0,70 na CV do treino.

## Registro
- Nome: `workspace.passos_magicos.risco_acompanhamento` · Versão: _n_ · Alias: `@champion`
- Entrada: features numéricas (nulos permitidos; faixas em `config.FEATURE_RANGES`)
- Saída: `status`, `erros`, `probabilidade`, `sinal_apoio`, `faixa`, `limiar`, `aviso`

## Análise de erros: quem permanece e quem cai para Quartzo
Só avaliação (não muda o gate nem o modelo promovido). Números da execução oficial na Databricks (notebook 02).

No teste (679 estudantes, origem 2024), 90 estão em Quartzo em t+1: **27 permanecem** (já estavam em
Quartzo) e **63 caem** (40 da Ágata, 20 da Ametista, 3 do Topázio). Ou seja, 70% dos casos são quedas,
justamente os estudantes que hoje ainda não aparecem como prioridade.

| Modelo | Recall permanência | Recall queda | Queda da Ágata | Queda da Ametista | Sinalizados | Acertos a cada 100 sinalizados |
|---|---|---|---|---|---|---|
| baseline_inde (promovido) | 27/27 | 39/63 (62%) | 39/40 | **0/20** | 158 (23%) | 42 |
| cand_logreg_tend | 27/27 | 49/63 (78%) | 36/40 | 13/20 | 254 (37%) | 30 |

IC de 95% (bootstrap com 1.000 reamostragens, baseline_inde):

| Métrica | Valor | IC 95% |
|---|---|---|
| PR-AUC | 0,554 | [0,447; 0,658] |
| Recall | 0,733 | [0,644; 0,819] |
| Precisão | 0,418 | [0,342; 0,497] |
| Brier | 0,123 | [0,109; 0,136] |
| Recall da queda | 0,619 | [0,500; 0,731] |
| Precisão da queda | 0,331 | [0,252; 0,421] |

Diferença de PR-AUC candidato − baseline_inde: −0,055 [−0,124; +0,003]; o candidato é melhor em só 3,4%
das reamostragens.

Leitura:
- O modelo promovido reconhece todos os estudantes que **permanecem** em Quartzo e quase todos que caem
  **da Ágata**: são os que já estão perto do corte de INDE 6,0.
- Ele **não vê** quem cai da Ametista (0 de 20). São quedas bruscas, de mais de uma faixa, que o INDE do
  ano t sozinho não antecipa.
- O candidato com tendência pega 13 dessas 20 quedas, mas sinaliza 96 estudantes a mais e é menos preciso.
  No agregado, ele não supera o baseline, e o gate manteve o modelo mais simples, como foi definido antes do treino.
- Próximo passo (não aplicado, para não ajustar o modelo olhando o teste): validar em um novo ciclo um sinal
  específico para a queda brusca, por exemplo com as features de tendência.

## Análise complementar: pedra em t+1 (multiclasse)
Sugerida pela equipe para descrever a trajetória completa, não só a queda para Quartzo. **Não é o alvo
oficial**: não passa pelo quality gate, não é registrada nem servida (`src/multiclass.py`, seção final do
notebook 02, run `complemento_pedra_multiclasse`).

- Mesmos pares t → t+1, features e divisão temporal do alvo oficial; Casa Mágica em t+1 fora.
- Classes ordenadas (Quartzo < Ágata < Ametista < Topázio); métrica principal: kappa quadrático (QWK).
- Baselines: repetir a pedra atual; logística só com o INDE. Candidatos: logística multinomial,
  ordinal (Frank & Hall) e gradient boosting, escolhidos pela CV agrupada do treino.

Transição observada (1.941 pares de 2022→2025; 1.927 com pedra conhecida em t): só **~51%** dos estudantes ficam na mesma pedra e **~94%**
mudam no máximo uma faixa. Dos 216 que estão em Quartzo em t+1, 152 vieram de outra pedra.

Execução oficial na Databricks (idêntica à local no teste), teste = origem 2024. Na CV do treino o
ordinal teve QWK 0,611:

| Modelo | QWK | Acurácia | F1 macro | Recall Quartzo | Acerto de quem muda |
|---|---|---|---|---|---|
| baseline_repete | 0,637 | 0,511 | 0,477 | 0,300 | 0,000 |
| baseline_inde | 0,605 | 0,490 | 0,419 | 0,111 | 0,039 |
| cand_ordinal (melhor na CV) | 0,625 | 0,510 | 0,468 | 0,422 | 0,226 |

Leitura: no agregado, o modelo **não supera** a regra "repete a pedra atual" (QWK 0,625 contra 0,637). Ele
acerta 23% de quem muda de pedra e encontra mais estudantes que vão para Quartzo (recall 0,42 contra
0,30), mas erra parte de quem fica. A pedra seguinte é difícil de prever com os indicadores do ano
anterior, o que reforça manter o alvo oficial binário, focado no sinal de apoio.

## Uso responsável e limitações
- Correlação ≠ causalidade; o modelo não explica por que um estudante tem risco.
- Saída sempre acompanhada de aviso; nunca usar isoladamente para decidir sobre um estudante.
- Base pequena e de uma única organização; desempenho pode variar entre fases.
- O IPP só existe a partir de 2023: no treino (origens 2022 e 2023) não há IPP do ano anterior, então
  `ipp_delta` fica toda nula e é descartada pelo imputador. Não afeta o modelo promovido, que usa só o INDE.
- A partição da validação cruzada depende da versão do scikit-learn; entre a execução local e a da Databricks
  o limiar muda levemente (ex.: 158 contra 161 sinalizados). Valem os números da Databricks.
