# Model card — risco_acompanhamento

> Resultados da execução oficial na Databricks: Job `passos_magicos_treino` de 28/12/2026, que gerou a
> **versão 5** (calibrada), salvo indicação em contrário. Marcados como "local": números que não foram
> exibidos na execução oficial (Brier da CV, sensibilidade do gate na CV, contagem por faixa de saída).

## Objetivo
Sinalizar estudantes que **talvez** precisem de acompanhamento adicional no próximo ciclo, para apoiar a
investigação da equipe pedagógica. Não substitui avaliação humana.

## Definição do problema (Requisito 1)
| Item | Definição |
|---|---|
| Objetivo | Antecipar quem estará na faixa mais baixa do INDE no próximo ciclo, para a equipe priorizar a conversa pedagógica |
| Unidade de análise | estudante-ano |
| População | estudantes avaliados no ano *t* que também aparecem no ano *t+1* (2022→2023, 2023→2024, 2024→2025) |
| Momento da previsão | após o fechamento dos indicadores do ano *t* |
| Variável-alvo | estudante na **Pedra Quartzo** (INDE < 6,0) no ano *t+1*; Casa Mágica em *t+1* fora (INDE com outra fórmula). `config.TARGET_STRATEGY = "quartzo_next_year"` |
| Hipótese de uso | a cada fechamento de ciclo, a equipe recebe a lista de sinalizados e decide, caso a caso, quem acompanhar |
| Features candidatas | indicadores do ano *t* (INDE, IAA, IEG, IPS, IPP, IDA, IPV, IAN), fase, idade, anos na PM, defasagem e a variação de cada indicador entre *t-1* e *t* |
| Features do modelo promovido | **só o INDE do ano *t*** |
| Excluídas | nome, RA, gênero, instituição, turma, avaliadores, recomendações, pedra do ano *t* (identificadores, sensíveis ou pós-fato) |

### Por que esse alvo
O notebook 01 compara quatro alvos possíveis (prevalência por ano de origem 2022 / 2023 / 2024):

| Alvo | Prevalência | Decisão |
|---|---|---|
| **Quartzo em t+1** | 9,1% / 11,4% / 13,3% | **escolhido**: definição oficial e estável (INDE < 6,0 em todos os anos) |
| Defasagem em t+1 | 61% / 40% / 49% | descartado: a regra da fase ideal mudou em 2024 e as fases foram renumeradas em 2025, o rótulo não é comparável entre anos |
| Não atingir o Ponto de Virada | — | descartado: sem rótulo observável nos anos seguintes |
| Queda do INDE | 51% / 50% / 59% | descartado: qualquer oscilação conta, sem significado pedagógico claro |

## Dados
- Base PEDE com 4 abas (2022–2025): **4.092 registros** de **2.017 estudantes** (860 / 1.014 / 1.156 / 1.062 por ano).
- Em 2025 o RA foi renumerado: os estudantes foram vinculados a 2024 por data de nascimento + gênero + ano
  de ingresso (706 de 767 vinculados).
- Pares *t → t+1* com rótulo: **1.941** de 3.030 registros que poderiam ter ano seguinte. **Prevalência do alvo: 11,4%** (221 positivos).
- **Perda por ausência em *t+1*: 35,9%** dos registros (estudante saiu, se formou ou não foi vinculado).
  O modelo só aprende com quem permanece na Associação: possível viés de evasão. Ausência de rótulo não
  equivale a ausência de risco: quem saiu ou ficou sem avaliação pode ter outro perfil.

## Validação
- **Treino:** 1.262 pares com origem em 2022 e 2023 (prevalência 10,4%) · **Teste:** 679 pares com origem em 2024 (prevalência 13,3%).
- Seleção de modelo e limiar: validação cruzada de 5 folds agrupada por estudante, **só no treino**.
  O teste é usado uma única vez, para o quality gate.

### Métricas (Requisito 3)
| Papel | Métrica | Justificativa |
|---|---|---|
| Principal | **PR-AUC** | classe positiva rara (~11%): a ROC-AUC fica otimista; a PR-AUC mede o acerto justamente nos casos raros |
| No limiar | Recall (≥ 0,60) | falso negativo é o erro mais caro: estudante que precisava de apoio não é sinalizado |
| No limiar | Precisão (≥ 0,30) | limita falsos alarmes para não sobrecarregar a equipe |
| Calibração | Brier (≤ 0,25) e curva de calibração | a saída é uma probabilidade e precisa ser confiável; o gate automático exige Brier ≤ 0,25; como verificação adicional, comparamos com o `baseline_prior` (0,116) |
| Complementares | ROC-AUC, F1 | comparação geral |
| Segmentos | métricas por fase, por trajetória (permanece / cai para Quartzo) e por gênero | evitar que a média esconda erros relevantes |

## Resultados no teste (origem 2024)
| Modelo | Features | PR-AUC | ROC-AUC | Recall | Precisão | F1 | Brier |
|---|---|---|---|---|---|---|---|
| baseline_prior (repete a prevalência) | — | 0,133 | 0,500 | 0,000 | 0,000 | 0,000 | 0,116 |
| baseline_defasagem¹ | defasagem | 0,217 | 0,708 | 0,822 | 0,230 | 0,359 | 0,185 |
| **baseline_inde (promovido)** | INDE | **0,554** | **0,876** | 0,733 | **0,418** | **0,532** | **0,089** |
| cand_logreg_tend (escolhido na CV) | 19 features | 0,498 | 0,841 | **0,844** | 0,299 | 0,442 | 0,095 |

Brier com a calibração de Platt (versão 5). Nas versões 2–4, sem calibração, era 0,123 no baseline_inde e
0,224 no candidato. PR-AUC, ROC-AUC, recall e precisão não mudam, porque a calibração preserva a ordem dos
estudantes. O Brier do baseline_defasagem (0,185) é da versão sem calibração.

¹ Recall, precisão e F1 do baseline_defasagem vêm da execução local; o limiar pode variar levemente na
Databricks (ver limitações). As demais métricas não dependem do limiar e são idênticas nas duas execuções.

Na validação cruzada do treino, a logística com tendência teve a maior PR-AUC entre os candidatos
(logística, random forest e gradient boosting, com e sem tendência) e foi o candidato levado ao teste.
Uma busca de hiperparâmetros do random forest (96 combinações) também ficou abaixo da logística na CV.

## Quality gate (Requisito 6)
Critérios definidos em `src/config.py` antes do treino:

| Critério | Limite | cand_logreg_tend | baseline_inde (critérios absolutos) |
|---|---|---|---|
| Ganho de PR-AUC sobre o melhor baseline | ≥ 0,02 | **−0,055 ✗** | +0,421 sobre o baseline_prior ✓ |
| Recall no limiar | ≥ 0,60 | 0,844 ✓ | 0,733 ✓ |
| Precisão no limiar | ≥ 0,30 | **0,299 ✗** | 0,418 ✓ |
| Brier (calibrado, v5) | ≤ 0,25 | 0,095 ✓ | 0,089 ✓ |

**Decisão: o candidato foi rejeitado e o `baseline_inde` foi promovido pela regra v2.**

**Regra de promoção v2** (`config.FALLBACK_ORDER`):
1. O candidato é promovido se passar em todos os critérios.
2. Se não passar, promove-se o modelo mais simples (`baseline_inde`, depois `baseline_defasagem`) que cumpra
   os critérios absolutos e supere o `baseline_prior` pela margem mínima de PR-AUC.
3. Se nenhum cumprir, nada é promovido e o `@champion` anterior permanece.

**Transparência:** a regra v2 foi adicionada depois da primeira execução local, quando o gate reprovou o
candidato e o pipeline ficaria sem modelo para o deploy. Ela foi fixada antes da execução oficial na
Databricks e não altera os critérios nem o modelo candidato.

### Por que um modelo simples em produção
- O modelo oficial é uma **regressão logística com o INDE**. A referência ingênua é o `baseline_prior`, que
  só repete a prevalência: o modelo oficial o supera por +0,42 de PR-AUC e cumpre todos os critérios absolutos.
- O candidato com 19 features **não superou** o modelo simples: diferença de PR-AUC de −0,055, IC 95%
  [−0,124; +0,003], e ele foi melhor em só 3,4% de 1.000 reamostragens (bootstrap pareado).
- Promover o mais simples quando o complexo não ganha é o gate funcionando, não conveniência. Além disso,
  um modelo de uma variável é fácil de explicar para a equipe pedagógica.

## Limiar e custo dos erros
- **Falso negativo:** estudante que precisava de apoio não é sinalizado → custo maior.
- **Falso positivo:** equipe revisa um caso sem necessidade → custo de tempo.
- O limiar é o maior valor que mantém recall ≥ 0,70 na CV do treino. Para o modelo promovido: **0,109** na
  escala calibrada (era 0,511 sem calibração; os mesmos estudantes são sinalizados, INDE < 6,92).
- Efeito no teste: 158 de 679 estudantes sinalizados (23%); 42 de cada 100 sinalizados de fato chegam a
  Quartzo; 24 dos 90 casos reais não são sinalizados (todos quedas, ver abaixo).

| Resultado observado em 2025 | Com alerta | Sem alerta | Total |
|---|---|---|---|
| Quartzo | 66 | 24 | 90 |
| Fora de Quartzo | 92 | 497 | 589 |
| Total | 158 | 521 | 679 |

Um alerta que não se confirmou em 2025 não prova que o acompanhamento seria inútil: o estudante pode ter
recebido apoio justamente por estar perto do limite.

## Calibração da probabilidade
As versões 2–4 usavam `class_weight="balanced"`, que infla a probabilidade: a média prevista no teste era
**0,31**, contra **0,133** de casos reais, e o Brier (0,123) ficava **pior que o do `baseline_prior`** (0,116).
O sinal sim/não estava correto, mas o número "probabilidade" não podia ser lido como chance.

Correção (`src/train.PlattCalibrator`, a partir da versão 5):
- Calibração de Platt (logística sobre o logit da probabilidade) ajustada **só no treino**, com as
  previsões fora do fold da validação cruzada agrupada por estudante. O teste não participa.
- O limiar passa a ser escolhido na escala calibrada, com a mesma regra (recall ≥ 0,70 na CV). Como a
  calibração é monotônica, os mesmos estudantes são sinalizados: o corte continua em INDE < 6,92.
- O calibrador vai dentro do modelo registrado; o endpoint devolve a probabilidade calibrada.

| | Média prevista no teste (real: 0,133) | Brier CV (treino) | Brier teste |
|---|---|---|---|
| Sem calibração | 0,31 | 0,171 | 0,123 |
| Com calibração (v5) | 0,085 | 0,079 (local) | **0,089** |

Curva de calibração no teste (execução oficial; 5 faixas de ~136 estudantes, da menor para a maior probabilidade):

| Faixa | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Prevista sem calibração | 0,056 | 0,127 | 0,225 | 0,414 | 0,730 |
| Prevista com calibração | 0,010 | 0,022 | 0,039 | 0,082 | 0,273 |
| Observada | 0,000 | 0,022 | 0,044 | 0,169 | 0,426 |

Leitura: a calibração corrige o exagero. No risco mais alto ela ainda **subestima** (0,27 previsto contra
0,43 observado na última faixa), coerente com a prevalência maior no teste (13,3%) que no treino (10,4%).

Faixas da saída no teste (execução local, com 161 sinalizados; na oficial são 158):

| Faixa da saída | Estudantes no teste | Chegaram a Quartzo | Probabilidade média prevista |
|---|---|---|---|
| alta (≥ 0,30) | 43 | 65% | 0,48 |
| média (limiar ≤ p < 0,30) | 118 | 32% | 0,16 |
| baixa (não sinalizado) | 518 | 4,6% | 0,03 |

A faixa "alta" concentra os casos mais certos: é a lista para começar quando a equipe não comporta todos os
sinalizados. O monitoramento acompanha a diferença entre previsto e observado.

## Comparação com regras fixas de INDE
O modelo promovido usa só o INDE, então ele equivale a uma regra de corte. A pergunta é justa:
por que não usar uma regra simples? No teste (679 estudantes, 90 casos, 63 quedas):

| Regra | Sinalizados | Recall | Precisão | Quedas antecipadas | Recall permanência |
|---|---|---|---|---|---|
| INDE < 6 (a própria definição de Quartzo) | 40 | 0,300 | 0,675 | 0/63 | 27/27 |
| INDE < 6,5 | 75 | 0,467 | 0,560 | 15/63 | 27/27 |
| **Modelo (corte aprendido no treino: INDE < 6,92)**² | 159 | 0,733 | 0,415 | 39/63 | 27/27 |
| INDE < 7 | 170 | 0,744 | 0,394 | 40/63 | 27/27 |

² O modelo sinaliza 158; a regra com o corte arredondado em duas casas sinaliza 159 (um estudante na fronteira).

Leitura:
- "Quem já está em Quartzo" (INDE < 6) acerta muito, mas **não antecipa nenhuma queda**: só repete o presente.
- O ganho do modelo não é uma fórmula sofisticada. É o **corte escolhido por dados e por uma regra de custo
  fixada antes do treino** (recall ≥ 0,70 na CV), que fica perto de 7 e não no 6 oficial. Esse corte é o
  que faz o sinal antecipar 39 das 63 quedas.
- O pipeline ainda acrescenta o que a regra sozinha não tem: validação de entrada, probabilidade calibrada,
  versionamento, gate, deploy com rollback e monitoramento. Se um modelo com mais informação passar no gate
  em um ciclo futuro, ele substitui o corte sem mudar o processo.

## Sensibilidade do quality gate
O gate usa o teste (origem 2024) uma única vez. Como teste de robustez, a mesma regra v2 foi aplicada às
métricas da **validação cruzada do treino** (só leitura, `sensibilidade_gate_cv.json`; não muda a decisão;
números da execução local):

| | Precisão na CV | Resultado |
|---|---|---|
| cand_logreg_tend | 0,296 | reprova (< 0,30) |
| baseline_inde | 0,251 | reprova (< 0,30) |

Na CV **nada seria promovido**. A causa é a prevalência: 10,4% no treino contra 13,3% no teste. Com menos
casos, a mesma regra de limiar (recall ≥ 0,70) gera mais falsos alarmes por acerto. Leitura honesta: a
promoção do `baseline_inde` depende do ano de teste estar na faixa de prevalência observada em 2024. O
critério de precisão não foi alterado; o monitoramento mensal acompanha precisão e recall por trajetória
assim que um novo ciclo tiver rótulo.

## Equidade por gênero
O gênero **não é feature** do modelo; é usado só para verificar se o erro se distribui de forma parecida.
Os rótulos foram harmonizados entre anos (2022 usa Menina/Menino; 2023–2025, Feminino/Masculino). Teste
(execução oficial, v5):

| Gênero | n | Prevalência | PR-AUC | Recall | Precisão | Brier |
|---|---|---|---|---|---|---|
| Feminino | 371 | 10,5% | 0,520 | 0,718 | 0,378 | 0,072 |
| Masculino | 308 | 16,6% | 0,579 | 0,745 | 0,452 | 0,110 |

Leitura: o recall é parecido (0,72 contra 0,75), ou seja, a chance de um caso real ser sinalizado não
depende do gênero. A precisão é menor no grupo feminino porque a prevalência é menor (10,5% contra 16,6%):
mais alarmes por acerto. Relatório agregado, sem identificação individual.

## Registro e deploy (Requisitos 5 e 7)
- Nome: `workspace.passos_magicos.risco_acompanhamento` · **Versão: 5** · Alias: **`@champion`** ·
  **`@anterior` = v4**. A v5 (28/12/2026) é o `baseline_inde` com calibração, promovido pelo deploy seguro do
  Job `passos_magicos_treino` (`deploy_status = promovido`). v2 e v3 vieram das execuções manuais dos
  notebooks e a v4 do Job, todas sem calibração.
- Tags da versão: `quality_gate`, `source_run_id`, `model`, `promotion_rule`, `deploy_status`, `deploy_em`
  (e `rollback_motivo` / `rollback_em` quando o smoke test reprova).
- Endpoint de Model Serving: **`passos-magicos-risco`** (CPU, Small, scale to zero), consumido pelo notebook 03
  e pelo cliente REST `scripts/client_rest.py`.
- Assinatura de entrada: `inde` (double). Campos extras enviados pelo cliente são ignorados; nulos são aceitos.
- Validação embutida no modelo: tipo numérico e faixa plausível (`config.FEATURE_RANGES`, INDE em [0, 10]).
  Entrada inválida retorna `status = erro` com a mensagem, sem derrubar as demais linhas.
- Saída: `status`, `erros`, `probabilidade` (calibrada a partir da versão 5), `sinal_apoio` (sim/não, pelo
  limiar), `faixa`, `limiar` e `aviso` de uso responsável. Faixas relativas ao limiar: **baixa** (não
  sinalizado), **média** (sinalizado) e **alta** (sinalizado com risco estimado ≥ 0,30, cerca de 3 vezes a
  prevalência do treino: prioridade dentro da lista). `config.FAIXA_ALTA`.
- **Deploy seguro** (notebook 03, `src/deploy.py`): a versão aprovada no gate vai primeiro para o endpoint,
  passa por um smoke test (versão servida, contrato de saída, entrada válida pontuada, entrada inválida
  rejeitada) e só então recebe `@champion`; o champion anterior vira `@anterior`. Se o smoke test falhar, o
  endpoint volta para o champion, a versão recebe as tags `deploy_status=rollback` e `rollback_motivo` e o
  Job falha (notificação). O parâmetro `simular_falha=sim` do Job demonstra esse caminho.
- **Rollback manual:** notebook 05 (alvo padrão `@anterior`, motivo obrigatório, mesmo smoke test).
- **Teste do rollback automático (28/12/2026):** Job de treino com `simular_falha = sim`. A nova versão foi
  servida e passou nas 4 verificações reais do smoke test (versão servida, contrato, entrada válida e
  inválida); a verificação `falha_simulada` reprovou. O endpoint voltou para a v5, o `@champion` não mudou e
  o Job falhou com `RuntimeError: Smoke test reprovou a v7 (falha_simulada). Endpoint revertido para v5`.
  As versões 6 e 7 ficaram registradas com `deploy_status = rollback`: o compute serverless refez a tarefa
  t03 sozinho (auto-otimização), apesar de `max_retries = 0`. Corrigido com `disable_auto_optimization` no
  t03 (`src/jobs.py`). O teste comprova a recuperação, mas não mede uma eventual interrupção do endpoint
  durante a troca de versão.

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
| Brier (calibrado, v5) | 0,089 | [0,072; 0,106] |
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
- No run do MLflow da v5, o parâmetro `n_features` registra 19 (as features candidatas oferecidas a todos os
  modelos), embora o modelo use só o INDE; a assinatura publicada exige apenas `inde`. A partir da próxima
  execução, `n_features` registra o que o modelo consome e `n_features_candidatas`, o que foi oferecido.
- A partição da validação cruzada depende da versão do scikit-learn; entre a execução local e a da Databricks
  o limiar muda levemente (ex.: 158 contra 161 sinalizados). Valem os números da Databricks.
- A tabela de inferência do endpoint não é suportada na Free Edition: chamadas externas ao endpoint não
  entram no monitoramento neste workspace (ver plano de monitoramento).
