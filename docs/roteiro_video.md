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

---

## Cenas

### Cena 1 · Abertura — 0:00 a 0:25 (25s)
**Tela:** câmera em destaque + slide 1 (capa).
**Quem fala:** pessoa 1.
> "Olá, somos o Grupo 20. Na Passos Mágicos, quem já está na Pedra Quartzo, a faixa mais baixa do INDE, a
> equipe já enxerga. Nosso projeto é sobre os alunos que ninguém está olhando: os que ainda estão bem, mas
> vão cair. Construímos na Databricks um pipeline que antecipa esse risco, do dado bruto ao modelo em produção."

### Cena 2 · O problema — 0:25 a 0:50 (25s)
**Tela:** slide 3 (70%).
**Quem fala:** pessoa 1.
> "O alvo é estar em Quartzo no ano seguinte, previsto com os indicadores do ano atual. No ano de teste,
> 63 dos 90 alunos que chegaram a Quartzo vieram de outra pedra, setenta por cento. É aí que o sinal de
> apoio faz diferença. E é sinal, não decisão: quem decide é a equipe pedagógica."

### Cena 3 · Pipeline executando — 0:50 a 1:30 (40s)
**Tela:**
1. Jobs & Pipelines → `passos_magicos_treino` → execução que gerou a v5 (grafo t01 → t02 → t03, tudo verde).
2. Clique em **t01** e role até o relatório de qualidade ("Sem problemas bloqueantes").
3. Catalog → `workspace` → `passos_magicos`: mostre as tabelas bronze, silver, gold, data_quality_report.

**Quem fala:** pessoa 2.
> "O pipeline roda como um Job da Databricks em três tarefas. A primeira leva a base PEDE pelas camadas
> bronze, silver e gold, com verificações de qualidade; se houver problema grave, o pipeline para. O RA vira
> hash e o nome é removido. A segunda treina e avalia, e a terceira registra e faz o deploy. Esta é a execução
> real que colocou a versão 5 em produção."

### Cena 4 · Experimentos no MLflow — 1:30 a 2:15 (45s)
**Tela:**
1. Experimento MLflow → lista de runs com as colunas de PR-AUC (baselines e candidatos lado a lado).
2. Abra o run do modelo final → aba de artefatos → `quality_gate_result.json`.
3. Corte rápido para o slide 8 (quem permanece × quem cai).

**Quem fala:** pessoa 2.
> "Cada modelo é um run no MLflow, com parâmetros, métricas e artefatos. Comparamos baselines com
> candidatos de 19 features, escolhidos só na validação do treino. No teste, o candidato perdeu para a
> logística que usa só o INDE, e o quality gate, com critérios fixados antes, promoveu o modelo simples.
> O achado: ele reconhece todos que permanecem em Quartzo e quase todas as quedas da Ágata, mas nenhuma das
> 20 quedas vindas da Ametista. Esse ponto cego está documentado e monitorado."

### Cena 5 · Modelo registrado — 2:15 a 2:40 (25s)
**Tela:** Catalog → Models → `risco_acompanhamento`: versão 5 com `@champion`, versão 4 com `@anterior`.
Clique na v5 e mostre a assinatura (entrada `inde`) e as tags (`quality_gate`, `deploy_status`).

**Quem fala:** pessoa 3.
> "O modelo fica no Unity Catalog. A versão 5, com probabilidade calibrada, é a champion; a 4 fica como
> anterior, pronta para rollback. As tags guardam o run de origem e o resultado do gate e do deploy."

### Cena 6 · Inferência no endpoint — 2:40 a 3:30 (50s)
**Tela:**
1. Serving → `passos-magicos-risco`: estado **Ready**, servindo a versão 5 (com o e-mail coberto).
2. Terminal: `python scripts/client_rest.py`.

**Saída esperada (v5):**
```
Entrada: {"inde": 6.8, ...}
  Probabilidade estimada: 13% (faixa media)
  Sinal de apoio: sim (limiar 0.11)
  Sinal de apoio à investigação pedagógica ...

Entrada: {"inde": 42.0, ...}
  Entrada rejeitada: inde: 42.0 fora da faixa [0.0, 10.0]
```
**Quem fala:** pessoa 3.
> "O modelo está publicado num endpoint de Model Serving, e este cliente REST consome a API. Um aluno com
> INDE 6,8 ainda não está em Quartzo, mas está abaixo do corte que o modelo aprendeu, perto de 6,9: ele é
> sinalizado na faixa média, com o aviso de que é apoio, não decisão. Uma entrada com INDE 42, impossível, é
> rejeitada com a mensagem de erro, sem derrubar as outras linhas."

### Cena 7 · Deploy seguro e rollback — 3:30 a 4:05 (35s)
**Tela:**
1. Job `passos_magicos_treino` → execução com `simular_falha = sim` (t03 vermelho).
2. Clique em t03 e role até a tabela do smoke test (`falha_simulada = false`) e a mensagem
   "Endpoint revertido para v5".
3. Catalog: versões 6 e 7 com `deploy_status: rollback`; a v5 continua `@champion`.

**Quem fala:** pessoa 4.
> "O deploy é seguro: a nova versão vai primeiro para o endpoint e passa por um smoke test. Só depois recebe o
> alias champion. Aqui forçamos uma falha com um parâmetro do Job: o teste reprovou, o endpoint voltou
> sozinho para a versão 5 e o Job falhou para avisar a equipe. A produção não parou."

### Cena 8 · Monitoramento e encerramento — 4:05 a 4:30 (25s)
**Tela:**
1. Job `passos_magicos_monitoramento`: agendamento mensal e a última execução verde, com o relatório
   (desempenho `ok`).
2. Slide 15 com a câmera em destaque.

**Quem fala:** pessoa 4 e depois o grupo.
> "Todo mês, outro Job verifica o desempenho por trajetória, as entradas rejeitadas e o drift, e avisa se algum
> limite for ultrapassado. A última execução aprovou a versão 5. Código, testes e documentação estão no
> GitHub. O modelo aponta quem pode cair; a equipe decide quem acompanhar. Obrigado!"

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

As falas somam cerca de 480 palavras: ritmo calmo para 4min30s, com tempo para as trocas de tela. Se passar de 5 minutos no ensaio, encurte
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
