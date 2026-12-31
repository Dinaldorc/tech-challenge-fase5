# Plano de monitoramento e governança

Executado pelo Job **`passos_magicos_monitoramento`** (notebook 04) no dia 1 de cada mês. Limites em
`config.MONITORING`; resultados em `workspace.passos_magicos.monitoring_report`. Se alguma verificação
conclusiva ultrapassar o limite, o Job **falha e notifica** (notificação configurada na tela do Job).
Verificações baseadas no log com menos de 30 chamadas na janela de 30 dias ficam como
`amostra_insuficiente`, não como alerta.

## Periodicidade
| Frequência | O quê | Onde | Ação se falhar |
|---|---|---|---|
| A cada deploy | smoke test no endpoint: versão servida, contrato de saída, entrada válida e inválida | notebook 03 (Job de treino) | rollback automático do endpoint para o `@champion`; Job falha e notifica |
| Contínua | latência, taxa de erro e volume do endpoint | métricas do Model Serving | investigar o endpoint ou o cliente |
| Mensal (dia 1, 8h) | operação e drift do log (30 dias); desempenho do `@champion` no ano mais recente com rótulo | Job `passos_magicos_monitoramento` (notebook 04) | Job falha e notifica; uma pessoa decide re-treino ou rollback (notebook 05) |
| Anual (nova base PEDE) | novo ano com rótulo: desempenho real por trajetória; re-treino pelo Job de treino, que passa de novo pelo gate | notebooks 01–03 | sem aprovação no gate, o `@champion` não muda |
| Sob demanda | rollback manual | notebook 05 | — |

O ciclo do problema é anual (o rótulo só existe no fechamento do ano seguinte). Por isso o desempenho real
muda uma vez por ano; o monitoramento mensal cobre o que muda antes disso: uso do endpoint, rejeições e
distribuição das entradas.

## Métricas operacionais
| Sinal | Fonte | Limite / ação |
|---|---|---|
| Latência e taxa de erro do endpoint | Model Serving (métricas do endpoint) | erro > 5% → investigar |
| % de entradas rejeitadas (`status = erro`) | `inference_log` + tabela de inferência do endpoint (30 dias) | > 10% → falha; revisar integração do cliente |
| Volume de chamadas por dia | `inference_log` | queda abrupta → verificar consumidor |

**Fontes do log.** O `inference_log` guarda as chamadas feitas pelos notebooks. As chamadas externas (cliente
REST, outras aplicações) entram pela **tabela de inferência do AI Gateway**
(`workspace.passos_magicos.endpoint_risco_payload`), que o notebook 03 tenta ativar no endpoint. O notebook 04
lê essa tabela e descarta as chamadas internas pelo `client_request_id` (`smoke_test`, `demo_nb03`), para
não contar duas vezes. Se o recurso não estiver disponível no workspace, o notebook 04 segue só com o
`inference_log` e registra a limitação.

**Situação neste workspace (28/12/2026):** a tabela de inferência **não é suportada** na Free Edition
(`NotFound: Inference table is not currently supported for this endpoint type in this workspace`). Por isso
as chamadas externas, como as do cliente REST, não chegam ao monitoramento. O log tem só as
demonstrações dos notebooks, que ficam fora dos limites, e as verificações de operação e drift do log ficam
como `amostra_insuficiente`.
Em um workspace com o recurso, basta rodar o notebook 03: nenhuma mudança de código.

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

### Execução de 31/12/2026 (v5, calibrada)
| Verificação | Valor | Limite | Status |
|---|---|---|---|
| PR-AUC (ano de origem 2024) | 0,554 | ≥ 0,45 | ok |
| Recall | 0,733 | ≥ 0,60 | ok |
| Recall da queda | 0,619 | ≥ 0,50 | ok |
| Recall da permanência | 1,000 | ≥ 0,90 | ok |
| Chamadas na janela de 30 dias | 20 (12 pelo endpoint, 8 pelo fallback; todas de demonstração) | — | info |
| % rejeitadas, % sinal "sim", PSI do INDE no log | — | — | amostra insuficiente (< 30) |

Resultado: **monitoramento aprovado**. Todas as 20 chamadas eram demonstrações do notebook 03, que têm uma
entrada inválida de propósito em cada quatro (25% de "rejeitadas"). Contá-las faria o monitoramento acusar
uma falha inexistente assim que passassem de 30. Por isso, a partir desta versão, o notebook 03 grava
`origem = demonstracao` e o notebook 04 separa essas chamadas (`src.monitoring.split_demo_calls`): elas
aparecem só como contagem informativa (`chamadas_demonstracao`). Os limites de operação e drift valem só
para chamadas reais.

Leitura honesta: "aprovado" aqui significa que o desempenho no último ano com rótulo está dentro dos limites.
Sem chamadas reais suficientes, o PSI operacional não é calculado, então a execução **não** permite concluir
que a distribuição das entradas em produção está estável. O PSI de 0,1075 (treino × teste, notebook 03) é uma
comparação histórica, em "atenção".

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
- Todo re-treino passa novamente pelo quality gate; o alias `@champion` só muda se aprovado **e** se o
  smoke test no endpoint passar.
- **Calibração:** comparar a média da probabilidade prevista com a taxa real do ano com rótulo. No teste
  (local), a calibração subestima as faixas de maior risco (0,27 previsto contra 0,43 observado), pois a
  prevalência subiu de 10,4% para 13,3%. Diferença persistente indica recalibrar no próximo re-treino.

## Rollback
- **Automático**, no deploy: smoke test reprovado → endpoint volta para o `@champion`, que não muda.
  Testado em 28/12/2026 com `simular_falha = sim` (versões 6 e 7 revertidas; endpoint manteve a v5).
- **Manual**, notebook 05: move `@champion` para `@anterior` (ou uma versão informada), com o mesmo smoke
  test e o motivo registrado nas tags das duas versões. Usado quando o monitoramento mensal ou a equipe
  pedagógica apontar problema no modelo em produção.

## Segurança e privacidade
- RA pseudonimizado (hash) e nome removido na camada silver; nenhum dado pessoal no GitHub.
- Tokens apenas via OAuth/variáveis de ambiente/secrets da Databricks.
- Acesso às tabelas e ao endpoint restrito via permissões do Unity Catalog.

## Limites de uso
- Previsão é sinal de apoio, não decisão. Revisão humana obrigatória antes de qualquer ação.
- Não usar para ranqueamento público, punição ou seleção de estudantes.
