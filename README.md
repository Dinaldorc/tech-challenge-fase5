# Passos Mágicos — pipeline de MLOps na Databricks

[![testes](https://github.com/Dinaldorc/tech-challenge-fase5/actions/workflows/tests.yml/badge.svg)](https://github.com/Dinaldorc/tech-challenge-fase5/actions/workflows/tests.yml)

Datathon Fase 5 (Pós Tech FIAP). Pipeline reproduzível que estima a necessidade de acompanhamento adicional
de estudantes da Associação Passos Mágicos: **dados → features → treino → avaliação → registro → deploy →
inferência → monitoramento**. Roteiro do desafio em [docs/](docs/Datathon_Fase_5_Databricks_Passos_Magicos_AI_Scientist.pdf).

> As previsões são **sinais de apoio à investigação pedagógica**, nunca rótulos definitivos sobre um estudante.

## Resumo
| | |
|---|---|
| Alvo | estudante na **Pedra Quartzo** (INDE < 6,0) no ano seguinte, previsto com os indicadores do ano atual |
| Dados | base PEDE 2022–2025: 4.092 registros, 1.941 pares ano → ano seguinte com rótulo, prevalência 11,4% |
| Validação | treino com origem em 2022–2023, teste com origem em 2024; CV agrupada por estudante só no treino |
| Modelo em produção | regressão logística com o INDE (`baseline_inde`), promovida pela regra v2 do quality gate |
| Resultado no teste | PR-AUC 0,554 (prevalência 0,133), recall 0,73, precisão 0,42, Brier 0,089; antecipa todos que permanecem em Quartzo e 62% dos que caem. Probabilidade calibrada (Platt, ajustada no treino) |
| Registro e deploy | `workspace.passos_magicos.risco_acompanhamento` v5 `@champion` (calibrada, gerada pelo Job de treino; `@anterior` = v4), endpoint `passos-magicos-risco`. Deploy seguro: endpoint → smoke test → `@champion`, com rollback automático e manual |
| CI | GitHub Actions roda os testes a cada push (`.github/workflows/tests.yml`); dependências fixadas |
| Orquestração | Job de treino sob demanda (01 → 02 → 03) e Job de monitoramento mensal (04), ambos executados com sucesso |

Detalhes, decisões e limitações em [docs/model_card.md](docs/model_card.md). Governança dos dados em
[docs/data_governance.md](docs/data_governance.md); perguntas orientadoras e respostas em [docs/perguntas_orientadoras.md](docs/perguntas_orientadoras.md).
Apresentação: [docs/Apresentacao_Datathon_Fase5_Grupo20.pptx](docs/Apresentacao_Datathon_Fase5_Grupo20.pptx);
roteiro do vídeo: [docs/roteiro_video.md](docs/roteiro_video.md); relatório técnico com as evidências da execução:
[docs/Relatorio_Tecnico_Datathon_Grupo20.pdf](docs/Relatorio_Tecnico_Datathon_Grupo20.pdf).

## Estrutura

```
notebooks/
  00_setup_jobs.py                  cria/atualiza os Jobs de treino e de monitoramento
  01_data_quality_and_features.py   bronze → silver → gold, verificações de qualidade
  02_train_and_evaluate.py          baselines + candidatos, MLflow, quality gate; complemento multiclasse
  03_register_and_inference.py      registro UC, deploy seguro (smoke test, @champion, rollback), inferência, drift
  04_monitoring.py                  monitoramento mensal: desempenho por trajetória, log, drift
  05_rollback.py                    rollback manual: @champion ← @anterior, com smoke test e motivo
src/
  config.py      nomes de tabelas/modelo, alvo, features, critérios do quality gate
  data.py        ingestão, padronização, pseudonimização, relatório de qualidade
  features.py    alvo t → t+1, pré-processamento, divisão temporal
  train.py       modelos, CV agrupada, calibração, limiar, métricas, quality gate, regras de INDE
  predict.py     validação de entrada + wrapper pyfunc servido
  deploy.py      deploy seguro no endpoint: smoke test, aliases, rollback
  monitoring.py  PSI / drift, verificações do monitoramento mensal, leitura da tabela de inferência
  jobs.py        definição dos Jobs (Lakeflow Jobs), versionada no Git
  multiclass.py  análise complementar: pedra em t+1 (não registrada nem servida)
scripts/client_rest.py   cliente REST do endpoint
tests/                   pytest (validação de entrada, alvo sem vazamento, gate, calibração, trajetórias, multiclasse, deploy/rollback, monitoramento, Jobs)
.github/workflows/       CI: testes a cada push
docs/                    architecture.md, model_card.md, monitoring_plan.md, data_governance.md, perguntas_orientadoras.md,
                         Apresentacao_Datathon_Fase5_Grupo20.pptx, roteiro_video.md, Relatorio_Tecnico_Datathon_Grupo20.pdf
```

## Como reproduzir

### 1. Databricks (execução oficial)
1. Crie a conta no [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. **Workspace → Create → Git folder** apontando para este repositório.
3. Rode o notebook 01 uma vez para criar o schema e o Volume; envie a base PEDE para
   `/Volumes/workspace/passos_magicos/raw/` e ajuste `RAW_FILE_NAME` em `src/config.py`.
4. Rode o notebook **00** uma vez para criar os Jobs e dispare **Run now** no Job `passos_magicos_treino`
   (ou rode os notebooks 01, 02 e 03 em ordem). Compute serverless.
5. O Job `passos_magicos_monitoramento` roda sozinho no dia 1 de cada mês; também pode ser disparado com **Run now**.

### Orquestração (Jobs)
| Job | Disparo | Tarefas |
|---|---|---|
| `passos_magicos_treino` | sob demanda; parâmetro `simular_falha` (nao/sim) | 01 dados/features → 02 treino/gate → 03 registro/deploy seguro/inferência |
| `passos_magicos_monitoramento` | mensal (dia 1, 8h, Brasília) | 04 monitoramento |

* O monitoramento **falha e notifica** quando um limite de `docs/monitoring_plan.md` é ultrapassado. Não há
  re-treino automático: uma pessoa avalia e dispara o Job de treino, que passa de novo pelo quality gate.
* Cada execução do treino registra uma nova versão; o `@champion` só muda se o gate aprovar **e** o smoke test
  no endpoint passar. Se o smoke test falhar, o endpoint volta para o champion e o Job falha.
  Para demonstrar: **Run now with different parameters** → `simular_falha = sim`.
* Rollback manual: notebook 05 (widgets `versao`, vazio = `@anterior`, e `motivo`).
* Os Jobs leem os notebooks do Git folder: dê **Pull** antes de disparar.

### 2. Local (VS Code) — desenvolvimento e testes
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pytest -q
```

### 3. Cliente REST
```bash
set DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
set DATABRICKS_TOKEN=<token>      # nunca versionar
python scripts/client_rest.py
```

## Recursos do ambiente e limitações

| Recurso | Status no workspace |
|---|---|
| Unity Catalog | Disponível (Free Edition, catálogo `workspace`) |
| Model Serving | **Confirmado**: endpoint `passos-magicos-risco` (CPU, Small, scale to zero) criado pelo notebook 03 e consumido pelo cliente REST. Se a criação falhar, o notebook usa `mlflow.pyfunc.load_model` (fallback; **não** é deploy em endpoint) e registra `canal = pyfunc_fallback` no log |
| Jobs | **Confirmado**: Jobs de treino (sob demanda) e de monitoramento (mensal, dia 1 às 8h, UTC-3) definidos em `src/jobs.py`, criados pelo notebook 00 e executados com sucesso em compute serverless (treino: 5min19s; monitoramento: 44s) |
| Compute | Apenas serverless (Free Edition) |
| Tabela de inferência (AI Gateway) | **Não suportada** neste workspace: o notebook 03 tenta ativar e registra a limitação; o monitoramento usa o `inference_log` |

## Privacidade
Nenhum dado da base está no repositório. O RA é convertido em hash e o nome é removido na camada silver.
Credenciais apenas via OAuth / variáveis de ambiente / secrets.

## Autor(es)
- Afonso Augusto Santana Sales Rios (RM 373057)
- Bruno Macedo da Silva (RM 374187)
- Dinaldo Ribeiro de Carvalho (RM 370350)
- Luís Gustavo Juliano de França (RM 371599)

**Grupo:** 20  
**Data:** 11/2026  
**Atualizado em:** 31/12/2026
