# Roteiro do vídeo — Datathon Fase 5 · Grupo 20

**Duração-alvo:** 4min30s (limite 5min; sobra 30s de folga).
**Exigências do PDF:** pelo menos uma pessoa do grupo aparecendo; mostrar a execução do pipeline, os
experimentos, o modelo registrado e uma inferência no ambiente implantado, tudo na Databricks.

**Formato sugerido:** gravação de tela com a câmera da pessoa que narra num canto (picture-in-picture), do
começo ao fim. Abertura e encerramento com a câmera em destaque. Uma pessoa narra tudo, ou o grupo divide
as cenas (indicado em "Quem fala").

---

## Antes de gravar (checklist)

1. **Acordar o endpoint 5 minutos antes.** Ele desliga sozinho quando fica sem uso (scale to zero) e a
   primeira chamada pode levar alguns minutos. Rode `python scripts/client_rest.py` uma vez antes e
   confirme que respondeu.
2. **Token fora da tela.** Defina `DATABRICKS_HOST` e `DATABRICKS_TOKEN` antes de começar a gravar, num
   terminal que não aparece no vídeo. Use, para gravar, um terminal novo que já herdou as variáveis, ou
   limpe a tela (`cls`) antes. Nunca rode `set` ou `echo %DATABRICKS_TOKEN%` com a gravação ligada.
3. **E-mail fora da tela.** O e-mail aparece no avatar (canto superior direito), no "Created by" do Serving e
   no caminho dos notebooks (`/Users/<e-mail>/...`). Evite abrir telas com o caminho completo ou aplique
   desfoque na edição.
4. **Abas prontas, na ordem das cenas:** apresentação (slides 1, 3, 8, 15) · Job `passos_magicos_treino`
   (execução da v5, verde) · Catalog `passos_magicos` (tabelas) · Experimento MLflow · Modelo
   `risco_acompanhamento` · Serving `passos-magicos-risco` · terminal do cliente REST · Job de treino
   (execução vermelha do rollback) · Job `passos_magicos_monitoramento`.
5. **Zoom do navegador em 125%** e notificações do sistema desligadas.
6. **Não rodar o Job de treino ao vivo:** ele leva vários minutos. Mostre as execuções já concluídas (é a
   evidência real) e diga isso na fala.
7. **Privacidade e evidências reais:** oculte notificações, dados de estudantes e identificadores de conta.
   Apresente apenas indicadores agregados ou entradas sintéticas. Não repita o deploy para a gravação: use a
   execução verde de 28/12 às 22h45 e a simulação já registrada.

## Cenas

### Cena 1 · Abertura — 0:00 a 0:25 (25s)
**Tela:** câmera em destaque + slide 1 (capa).
**Quem fala:** pessoa 1.
> Olá, somos o Grupo 20. Quem pode precisar de apoio amanhã? Para ajudar a Associação Passos Mágicos a responder a essa pergunta, criamos no Databricks um modelo que estima o risco educacional e ajuda a equipe pedagógica a planejar o acompanhamento.

### Cena 2 · O problema — 0:25 a 0:50 (25s)
**Tela:** slide 3 (70%).
**Quem fala:** pessoa 1.
> O objetivo é prever, com os indicadores atuais, quem estará na faixa Quartzo no ano seguinte. Essa faixa corresponde a um INDE abaixo de seis. Dos noventa estudantes em Quartzo em 2025, sessenta e três vieram de outras faixas. São setenta por cento.

### Cena 3 · Pipeline executando — 0:50 a 1:30 (40s)
**Tela:**
1. Jobs & Pipelines → `passos_magicos_treino` → execução que gerou a v5 (grafo t01 → t02 → t03, tudo verde).
2. Clique em **t01** e role até o relatório de qualidade ("Sem problemas bloqueantes").
3. Catalog → `workspace` → `passos_magicos`: mostre as tabelas bronze, silver, gold, data_quality_report.

**Quem fala:** pessoa 2.
> Esta execução colocou a versão cinco em produção. Na primeira tarefa, organizamos a base PEDE nas camadas bronze, silver e gold. Verificamos a qualidade dos dados, removemos nomes e substituímos o registro acadêmico por um hash. A segunda tarefa treina e compara os modelos. A terceira registra a versão aprovada, publica o modelo e testa o endpoint.

### Cena 4 · Experimentos no MLflow — 1:30 a 2:15 (45s)
**Tela:**
1. Experimento MLflow → lista de runs com as colunas de PR-AUC (baselines e candidatos lado a lado).
2. Abra o run do modelo final → aba de artefatos → `quality_gate_result.json`.
3. Corte rápido para o slide 8 (quem permanece × quem cai).

**Quem fala:** pessoa 2.
> No MLflow, cada execução registra parâmetros, métricas e artefatos. O candidato com dezenove atributos identificou mais casos, mas ficou abaixo da precisão mínima e perdeu em PR-AUC. A regra alternativa promoveu a regressão logística que usa apenas o INDE. Ela identificou os vinte e sete estudantes que permaneceram em Quartzo e trinta e nove das sessenta e três quedas. Nenhuma das vinte quedas vindas da Ametista gerou alerta. Precisamos investigar essas quedas no próximo ciclo.

### Cena 5 · Modelo registrado — 2:15 a 2:40 (25s)
**Tela:** Catalog → Models → `risco_acompanhamento`: versão 5 com `@champion`, versão 4 com `@anterior`.
Clique na v5 e mostre a assinatura (entrada `inde`) e as tags (`quality_gate`, `deploy_status`).

**Quem fala:** pessoa 3.
> O Unity Catalog mostra a versão cinco calibrada como champion e a quatro como anterior. A assinatura exige apenas o INDE. As tags identificam a execução de origem, a aprovação nos critérios de qualidade e o resultado da implantação.

### Cena 6 · Inferência no endpoint — 2:40 a 3:30 (50s)
**Tela:**
1. Serving → `passos-magicos-risco`: estado **Ready**, servindo a versão 5 (com o e-mail coberto).
2. Terminal: `python scripts/client_rest.py`.

**Demonstração ao vivo**

Mostre a probabilidade, a faixa, o sinal e a mensagem de erro para INDE 42. Confirme os valores no ensaio. Se precisar ilustrar a execução anterior, identifique a tela como saída do notebook 03 de 28/12. Ali, INDE 5,4442 produziu 49,12% e sinal positivo. O cliente REST pode usar outras entradas.

**Quem fala:** pessoa 3.
> O endpoint está pronto e serve a versão cinco. Aqui, o cliente envia os dados e recebe uma estimativa de risco. Quando a probabilidade atinge cerca de onze por cento, o modelo sugere uma revisão pedagógica. Este outro exemplo tem INDE quarenta e dois. Como o índice deve ficar entre zero e dez, o serviço informa o erro nessa linha e devolve as previsões das entradas válidas.

### Cena 7 · Deploy seguro e rollback — 3:30 a 4:05 (35s)
**Tela:**
1. Job `passos_magicos_treino` → execução com `simular_falha = sim` (t03 vermelho).
2. Clique em t03 e role até a tabela do smoke test (`falha_simulada = false`) e a mensagem
   "Endpoint revertido para v5".
3. Catalog: versões 6 e 7 com `deploy_status: rollback`; a v5 continua `@champion`.

**Quem fala:** pessoa 4.
> Antes de promover uma versão, o sistema testa o endpoint. Nesta execução, simulamos uma falha na versão sete. O teste reprovou a versão, o sistema restaurou a cinco e manteve o alias champion. O Job aparece em vermelho para que a equipe investigue a ocorrência.

### Cena 8 · Monitoramento e encerramento — 4:05 a 4:30 (25s)
**Tela:**
1. Job `passos_magicos_monitoramento`: agendamento mensal e a execução de 31/12 às 06h34. Mostre os quatro resultados `ok`, as 20 chamadas registradas (todas de demonstração, feitas no notebook 03) e `amostra_insuficiente` para o PSI.
2. Slide 15 com a câmera em destaque.

**Quem fala:** pessoa 4 e depois o grupo.
> As quatro métricas históricas atenderam aos limites. As vinte chamadas registradas eram demonstrações e faltaram dados reais para avaliar o drift. O modelo sinaliza riscos. A equipe pedagógica decide como apoiar cada estudante. Obrigado!

---

## Tempo total

| Cena | Tempo | Acumulado |
|---|---|---|
| 1 · Abertura | 25s | 0:25 |
| 2 · Problema | 25s | 0:50 |
| 3 · Pipeline | 40s | 1:30 |
| 4 · MLflow | 45s | 2:15 |
| 5 · Modelo registrado | 25s | 2:40 |
| 6 · Inferência | 50s | 3:30 |
| 7 · Rollback | 35s | 4:05 |
| 8 · Monitoramento e encerramento | 25s | 4:30 |

As falas somam cerca de 400 palavras: ritmo calmo para 4min30s, com tempo para as trocas de tela. Se passar de 5 minutos no ensaio, encurte
primeiro a cena 4 (tire o corte para o slide 8) e depois a cena 3 (pule a tela do Catalog).

## Cobertura das exigências

| Exigência do PDF | Cena |
|---|---|
| Pessoa do grupo aparecendo | 1 e 8 (e a câmera no canto em todas) |
| Execução do pipeline | 3 |
| Experimentos | 4 |
| Modelo registrado | 5 |
| Inferência no ambiente implantado | 6 |
| Implementação na Databricks | 3 a 8 |
