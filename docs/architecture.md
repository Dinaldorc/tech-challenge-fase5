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
                                  │  alias @champion só se gate aprovado
                                  ▼
                   Model Serving endpoint  passos-magicos-risco   (ou fallback pyfunc)
                                  │
                                  ▼
            cliente (notebook 03 / scripts/client_rest.py) ──▶ inference_log + drift (PSI)
                                  │
             notebook 04          ▼   (Job mensal)
              desempenho do @champion por trajetória + log + drift ──▶ monitoring_report
                                  │  falha e notifica se um limite for ultrapassado
                                  ▼
              pessoa avalia ──▶ Run now no Job de treino (01 → 02 → 03) ──▶ quality gate
```

## Orquestração (Lakeflow Jobs)

| Job | Disparo | Tarefas | Definição |
|---|---|---|---|
| `passos_magicos_treino` | sob demanda (Run now) | t01 → t02 → t03, com dependências; 1 nova tentativa em 01 e 02 | `src/jobs.py` |
| `passos_magicos_monitoramento` | mensal, dia 1 às 8h (Brasília) | t04 | `src/jobs.py` |

* Orquestração (o quê e em que ordem) e disparo (quando) são separados: o treino é orquestrado mas
  disparado por uma pessoa, porque a base PEDE muda uma vez por ano; o monitoramento é agendado.
* Re-treino condicionado a evidência e com aprovação humana: o monitoramento não dispara o treino sozinho.
* Os Jobs são criados pelo notebook 00 a partir de `src/jobs.py` (definição versionada e testada).
* Não é CI/CD completo: não há testes automáticos a cada push nem deploy automático por branch.

## Decisões

| Decisão | Motivo |
|---|---|
| Lógica em `src/`, notebooks só orquestram | Testável localmente (pytest) e versionado no Git |
| Divisão temporal (treino passado → teste último ano) | Simula o uso real e evita resultado otimista |
| CV agrupada por estudante no treino | O mesmo estudante aparece em anos diferentes |
| Modelo logado como `pyfunc` com validação embutida | Endpoint e fallback aplicam as mesmas regras de entrada e retornam erro por linha |
| Alias `champion` condicionado ao gate | Promoção não depende de escolha manual |
| Regra v2: sem candidato aprovado, promove o modelo mais simples que cumpre os critérios absolutos | O deploy não fica sem modelo e nunca promove algo pior que a referência ingênua |
| Notebooks limpam `src.*` de `sys.modules` | Depois de um Pull no Git folder, a sessão serverless lê o código novo sem reiniciar |
| Análise complementar (pedra em t+1, multiclasse) em run separado, sem tag `quality_gate` | Não se confunde com o modelo oficial no notebook 03 |

## Limitações do ambiente (Databricks Free Edition)

- Unity Catalog: disponível (catálogo `workspace`)
- Model Serving: confirmado; endpoint `passos-magicos-risco` criado pelo notebook 03 (CPU, sem GPU)
- Compute: somente serverless
- Jobs (serverless): confirmados; treino sob demanda e monitoramento mensal, criados pelo notebook 00 e executados com sucesso
