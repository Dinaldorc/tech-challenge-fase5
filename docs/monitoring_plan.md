# Plano de monitoramento e governança

Executado pelo Job **`passos_magicos_monitoramento`** (notebook 04) no dia 1 de cada mês. Limites em
`config.MONITORING`; resultados em `workspace.passos_magicos.monitoring_report`. Se alguma verificação
conclusiva ultrapassar o limite, o Job **falha e notifica** (notificação configurada na tela do Job).
Verificações baseadas no log com menos de 30 chamadas na janela de 30 dias ficam como
`amostra_insuficiente`, não como alerta.

## Métricas operacionais
| Sinal | Fonte | Limite / ação |
|---|---|---|
| Latência e taxa de erro do endpoint | Model Serving (métricas do endpoint) | erro > 5% → investigar |
| % de entradas rejeitadas (`status = erro`) | `inference_log` (30 dias) | > 10% → falha; revisar integração do cliente |
| Volume de chamadas por dia | `inference_log` | queda abrupta → verificar consumidor |

## Qualidade dos dados de entrada / drift
| Sinal | Como | Limite |
|---|---|---|
| PSI por feature (referência = treino) | `src/monitoring` | > 0,1 atenção · > 0,2 falha |
| % nulos por feature | idem | aumento > 10 p.p. |
| % `sinal_apoio = sim` no log vs. no ano de referência (23% no teste) | `inference_log` (30 dias) | mais que o dobro ou menos que a metade → falha |

### Primeira execução do Job de monitoramento (26/12/2026, v4)
| Verificação | Valor | Limite | Status |
|---|---|---|---|
| PR-AUC (ano de origem 2024) | 0,554 | ≥ 0,45 | ok |
| Recall | 0,733 | ≥ 0,60 | ok |
| Recall da queda | 0,619 | ≥ 0,50 | ok |
| Recall da permanência | 1,000 | ≥ 0,90 | ok |
| Chamadas na janela de 30 dias | 16 (8 pelo endpoint, 8 pelo fallback) | — | info |
| % rejeitadas, % sinal "sim", PSI do INDE no log | — | — | amostra insuficiente (< 30) |

Resultado: **monitoramento aprovado**. As verificações do log só passam a valer com uso real do endpoint.

### Situação observada na execução oficial
- PSI do INDE entre treino (origem 2022–2023) e teste (origem 2024): **0,1075 → atenção**.
- A prevalência de Quartzo em *t+1* subiu de 9,1% (2022) para 11,4% (2023) e 13,3% (2024). Se a tendência
  continuar, o limiar escolhido no treino tende a sinalizar menos casos do que o necessário.

## Qualidade do modelo
- O rótulo chega com ~1 ano de atraso, e o `inference_log` não guarda identificador do estudante
  (privacidade). Por isso o notebook 04 mede o desempenho avaliando o `@champion` no ano de origem mais
  recente com rótulo na tabela gold. Quando uma nova base PEDE é carregada (notebook 01), esse ano avança.
- Acompanhar o recall **separado por trajetória** (`src.train.trajectory_metrics`), não só o agregado:
  - **recall da permanência** (já estava em Quartzo): esperado perto de 100%; queda indica problema grave;
  - **recall da queda** (vinha de Ágata, Ametista ou Topázio): no teste foi 62% [50%; 73%]; é o caso que
    a equipe mais precisa antecipar;
  - **quedas vindas da Ametista**: 0 de 20 no teste, ponto cego conhecido do modelo atual.
- Reavaliar/re-treinar se a PR-AUC cair abaixo de 0,45 (limite inferior do IC 95% do teste) ou o recall cair
  abaixo de 0,60 (critério do gate).
- Reavaliar também se o recall da queda cair abaixo de 50% (limite inferior do IC do teste).
- Todo re-treino passa novamente pelo quality gate; o alias `@champion` só muda se aprovado.

## Segurança e privacidade
- RA pseudonimizado (hash) e nome removido na camada silver; nenhum dado pessoal no GitHub.
- Tokens apenas via OAuth/variáveis de ambiente/secrets da Databricks.
- Acesso às tabelas e ao endpoint restrito via permissões do Unity Catalog.

## Limites de uso
- Previsão é sinal de apoio, não decisão. Revisão humana obrigatória antes de qualquer ação.
- Não usar para ranqueamento público, punição ou seleção de estudantes.
