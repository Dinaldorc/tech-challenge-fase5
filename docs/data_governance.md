# Governança dos dados

Os dados são de **estudantes da Associação Passos Mágicos, em grande parte menores de idade**. O projeto
trata a base como dado pessoal sensível (LGPD): uso só para a finalidade do Datathon, mínimo necessário,
pseudonimização e nenhum dado pessoal fora da Databricks.

## Origem, finalidade e responsáveis
| Item | Definição |
|---|---|
| Fonte | Base PEDE 2022–2025 (`BASE DE DADOS PEDE - DATATHON.xlsx`), fornecida pela FIAP/Passos Mágicos para o Datathon |
| Finalidade | Sinal de apoio pedagógico (risco de Pedra Quartzo no ano seguinte). Nenhum outro uso |
| Controlador dos dados | Associação Passos Mágicos |
| Responsáveis pelo tratamento neste projeto | Grupo 20 (autores no README), no workspace Databricks do grupo |
| Quem usa o resultado | Equipe pedagógica, sempre com revisão humana (ver model card, uso responsável) |

## Onde os dados ficam
| Camada | Local | Conteúdo | Dado pessoal? |
|---|---|---|---|
| Arquivo original | UC Volume `workspace.passos_magicos.raw` | planilha original | **sim** (nome, RA, data de nascimento) |
| Bronze | `bronze_pede` | todas as abas como texto, sem transformação | **sim**: acesso restrito aos autores |
| Silver | `silver_pede` | 1 linha por estudante-ano; RA → `student_id` (hash), nome, RA e data de nascimento removidos | pseudonimizado |
| Gold | `gold_features` | pares t → t+1, features, alvo; pedra e gênero só para análise de erros e equidade | pseudonimizado |
| Logs | `inference_log`, tabela de inferência do endpoint, `monitoring_report` | só features numéricas e saídas do modelo, **sem identificador** | não |
| GitHub | repositório | código e documentação; `data/` está no `.gitignore` | **não**: nenhum dado no Git |
| Máquina local | `data/` (ignorado pelo Git) | cópia para desenvolvimento e testes | sim: apagar ao fim do projeto |

## Minimização e uso de atributos
- **Removidos na silver:** nome, RA (vira hash), data de nascimento (usada antes só para vincular 2025 a 2024).
- **Nunca são features** (`config.EXCLUDED_FROM_FEATURES`): nome, RA, `student_id`, gênero, instituição de
  ensino, turma, avaliadores, recomendações e a pedra do ano *t*.
- **Gênero** fica na gold só para a verificação de equidade (relatório agregado, no model card). Os rótulos
  foram harmonizados entre anos (Menina/Menino → Feminino/Masculino).
- O `student_id` serve só para juntar anos do mesmo estudante e agrupar a validação cruzada; não sai da gold.
- O modelo em produção recebe **só o INDE** e não devolve nada que identifique o estudante.

## Pseudonimização: o que ela garante e o que não garante
- `student_id` = SHA-256 do RA, truncado. É **pseudonimização, não anonimização**: quem tem a lista de RAs
  consegue refazer o hash. Por isso as tabelas silver e gold continuam com acesso restrito.
- Melhoria indicada para produção: hash com "sal" guardado em um secret da Databricks (não aplicada, para
  não depender de configuração de secrets na Free Edition).
- Em 2025 o RA foi renumerado. A ligação com 2024 usa data de nascimento + gênero + ano de ingresso, só
  dentro do notebook 01; as chaves ambíguas (51) ficam sem vínculo, em vez de arriscar juntar dois estudantes.

## Acesso
- Tabelas, volume, modelo e endpoint ficam no Unity Catalog do workspace do grupo; permissões só para os
  autores. O endpoint exige token pessoal da Databricks.
- Tokens: só por variável de ambiente (`DATABRICKS_TOKEN`) no cliente REST, com escopo mínimo e validade
  curta; nunca no código, em notebook ou no chat. Revogar ao fim do projeto.
- Capturas de tela para a entrega: cobrir e-mail e qualquer dado pessoal.

## Qualidade e linhagem
- O notebook 01 grava `data_quality_report` (nulos e valores fora da faixa por coluna) e verifica duplicidades
  por estudante-ano. Se `src.data.assert_quality` encontrar um problema bloqueante, o notebook falha e o Job
  de treino para antes do treino.
- Linhagem: cada versão do modelo no Unity Catalog tem as tags `source_run_id`, `model`, `quality_gate` e
  `promotion_rule`. O run do MLflow guarda parâmetros, métricas, artefatos de avaliação e as versões das
  bibliotecas. As tabelas Delta guardam o histórico de alterações (time travel).
- Decisões de deploy e rollback ficam nas tags da versão (`deploy_status`, `rollback_motivo`,
  `rollback_manual`, `retirado_em`).

## Retenção e descarte
- Logs de inferência e de monitoramento: manter enquanto o modelo estiver em uso, para auditoria.
- Ao fim do Datathon: apagar a cópia local em `data/`, revogar tokens e, se o workspace for desativado,
  remover o volume e as tabelas bronze/silver/gold.

## Limites de uso
- Sinal de apoio, não decisão: revisão humana obrigatória antes de qualquer ação.
- Proibido usar para ranqueamento público, punição, seleção ou exclusão de estudantes.
- Correlação não é causalidade: o modelo não explica por que um estudante tem risco.
