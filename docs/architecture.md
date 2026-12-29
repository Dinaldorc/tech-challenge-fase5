# Arquitetura

```
Base PEDE (xlsx) ──upload──▶ UC Volume  workspace.passos_magicos.raw
                                  │
             notebook 01          ▼
                         bronze_pede  (bruto, todas as abas, como texto)
                                  │  padronização, tipos, RA → hash, remove nome
                                  ▼
                         silver_pede  (1 linha por estudante-ano)  ──▶ data_quality_report
                                  │  join t → t+1, alvo (Quartzo em t+1) observado em t+1
                                  ▼
                         gold_features  (features do ano t + pedra do ano t só para análise de erros)
                                  │
             notebook 02          ▼
              MLflow experiment: baselines + candidatos (CV agrupada por estudante no treino)
                                  │  teste temporal (último ano) + quality gate
                                  ▼
             notebook 03   UC Model Registry  workspace.passos_magicos.risco_acompanhamento
                                  │  (run_id recebido do 02 por task value)
                                  │  gate aprovado? ── não ──▶ versão registrada, @champion não muda
                                  ▼ sim
                   Model Serving endpoint  passos-magicos-risco  ◀── nova versão
                                  │  smoke test: versão servida, contrato, válida/inválida
                                  ├── reprovado ──▶ endpoint volta ao @champion, tags de rollback, Job falha
                                  ▼ aprovado
                   @anterior ← champion antigo · @champion ← nova versão
                                  │
                                  ▼
            cliente (notebook 03 / scripts/client_rest.py) ──▶ inference_log + tabela de inferência + drift
                                  │
             notebook 04          ▼   (Job mensal)
              desempenho do @champion por trajetória + log + drift ──▶ monitoring_report
                                  │  falha e notifica se um limite for ultrapassado
                                  ▼
              pessoa avalia ──▶ Run now no Job de treino (01 → 02 → 03) ──▶ quality gate
                           └──▶ ou rollback manual (notebook 05: @champion ← @anterior)
```

## Integração contínua (GitHub Actions)

`.github/workflows/tests.yml` roda a cada push e pull request na `main`: instala as versões fixadas de
`requirements.txt`, compila `src/`, `scripts/`, `notebooks/` e `tests/` e executa o `pytest`. Os testes
cobrem dados, validação de entrada, trajetórias, calibração, deploy seguro e rollback (com operações simuladas),
monitoramento e a definição dos Jobs. O modelo registrado fixa as mesmas bibliotecas na versão da Databricks
(`pip_requirements` no notebook 02).

## Orquestração (Lakeflow Jobs)

| Job | Disparo | Tarefas | Definição |
|---|---|---|---|
| `passos_magicos_treino` | sob demanda (Run now) | t01 → t02 → t03, com dependências; 1 nova tentativa em 01 e 02; parâmetro `simular_falha` (nao/sim) | `src/jobs.py` |
| `passos_magicos_monitoramento` | mensal, dia 1 às 8h (Brasília) | t04 | `src/jobs.py` |

* Orquestração (o quê e em que ordem) e disparo (quando) são separados: o treino é orquestrado mas
  disparado por uma pessoa, porque a base PEDE muda uma vez por ano; o monitoramento é agendado.
* Re-treino condicionado a evidência e com aprovação humana: o monitoramento não dispara o treino sozinho.
* Os Jobs são criados pelo notebook 00 a partir de `src/jobs.py` (definição versionada e testada).
* CI: testes automáticos a cada push (GitHub Actions). CD: o deploy no endpoint é automático dentro do Job de
  treino, condicionado ao gate e ao smoke test, com rollback automático. Não há deploy por branch nem
  ambiente de homologação separado (Free Edition: um workspace).

## Decisões

| Decisão | Motivo |
|---|---|
| Lógica em `src/`, notebooks só orquestram | Testável localmente (pytest) e versionado no Git |
| Divisão temporal (treino passado → teste último ano) | Simula o uso real e evita resultado otimista |
| CV agrupada por estudante no treino | O mesmo estudante aparece em anos diferentes |
| Modelo logado como `pyfunc` com validação embutida | Endpoint e fallback aplicam as mesmas regras de entrada e retornam erro por linha |
| Alias `champion` condicionado ao gate **e ao smoke test no endpoint** | Promoção não depende de escolha manual e nunca aponta para uma versão que o endpoint não serve |
| Deploy antes do alias, rollback automático, alias `@anterior` | Falha no endpoint não deixa produção sem modelo; rollback manual em um passo (notebook 05) |
| Calibração de Platt ajustada na CV do treino | `class_weight` inflava a probabilidade; a saída agora pode ser lida como chance |
| Dependências fixadas (`requirements.txt`) | Mesmo resultado na CI, local e Databricks; a partição da CV depende da versão do scikit-learn |
| Regra v2: sem candidato aprovado, promove o modelo mais simples que cumpre os critérios absolutos | O deploy não fica sem modelo e nunca promove algo pior que a referência ingênua |
| Notebooks limpam `src.*` de `sys.modules` | Depois de um Pull no Git folder, a sessão serverless lê o código novo sem reiniciar |
| Análise complementar (pedra em t+1, multiclasse) em run separado, sem tag `quality_gate` | Não se confunde com o modelo oficial no notebook 03 |

## Limitações do ambiente (Databricks Free Edition)

- Unity Catalog: disponível (catálogo `workspace`)
- Model Serving: confirmado; endpoint `passos-magicos-risco` criado pelo notebook 03 (CPU, sem GPU)
- Compute: somente serverless
- Jobs (serverless): confirmados; treino sob demanda e monitoramento mensal, criados pelo notebook 00 e executados com sucesso
- Tabela de inferência do AI Gateway: **não suportada** neste workspace. O notebook 03 tenta ativar e recebe
  `NotFound: Inference table is not currently supported for this endpoint type in this workspace` (28/12/2026).
  O código fica pronto para um workspace que tenha o recurso; aqui o monitoramento usa só o `inference_log`
- Um único workspace: sem ambientes separados de desenvolvimento e produção
