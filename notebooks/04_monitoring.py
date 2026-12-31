# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 — Monitoramento do modelo em produção (Job mensal)
# MAGIC
# MAGIC Executado pelo Job `passos_magicos_monitoramento` no dia 1 de cada mês. Limites em
# MAGIC `config.MONITORING` (os mesmos de `docs/monitoring_plan.md`).
# MAGIC
# MAGIC 1. **Desempenho** do `@champion` no ano de origem mais recente com rótulo observado: PR-AUC, recall e
# MAGIC    recall separado por trajetória (quem **permanece** em Quartzo e quem **cai** para Quartzo).
# MAGIC 2. **Operação e drift** a partir do `inference_log` dos últimos 30 dias: chamadas, % de entradas
# MAGIC    rejeitadas, % de sinal "sim" e PSI das entradas. Com poucas chamadas, o resultado é
# MAGIC    "amostra_insuficiente", não um alerta.
# MAGIC 3. Grava tudo em `monitoring_report` e **falha** se alguma verificação conclusiva ultrapassar o limite.
# MAGIC    A falha notifica a equipe; o re-treino é decidido por uma pessoa (Job `passos_magicos_treino`).
# MAGIC
# MAGIC O log de inferência não guarda identificador do estudante (privacidade). Por isso o desempenho é
# MAGIC medido na tabela gold, onde o rótulo já é conhecido, e não juntando previsões a rótulos.

# COMMAND ----------

import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
for _mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_mod]

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src import config
from src.features import temporal_split
from src.monitoring import (demo_info_row, failed_checks, inference_log_checks, parse_payload_table,
                            performance_checks, recent_window, split_demo_calls)
from src.train import evaluate, trajectory_metrics

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
now = pd.Timestamp.now(tz="UTC")
crit = config.MONITORING

# COMMAND ----------

# MAGIC %md ## 1. Modelo em produção

# COMMAND ----------

champion = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
features = model.metadata.get_input_schema().input_names()
print(f"{config.MODEL_NAME} v{champion.version} (@{config.CHAMPION_ALIAS}) | features: {features}")

# COMMAND ----------

# MAGIC %md ## 2. Desempenho no ano mais recente com rótulo (por trajetória)

# COMMAND ----------

gold = spark.table(config.TABLE_FEATURES).toPandas()
train, latest = temporal_split(gold)
label_year = int(latest[config.YEAR_COL].iloc[0])

out = model.predict(latest[features].astype(float))
valid = (out["status"] == "ok").to_numpy()
proba = out.loc[valid, "probabilidade"].astype(float).to_numpy()
threshold = float(out.loc[valid, "limiar"].iloc[0])
y = latest.loc[valid, config.TARGET_COL].to_numpy()
pedra_t = latest.loc[valid, "pedra"].reset_index(drop=True)

metrics = {**evaluate(y, proba, threshold), **trajectory_metrics(pedra_t, y, proba, threshold)}
reference_flag_rate = float((out.loc[valid, "sinal_apoio"] == "sim").mean())
print(f"Ano de origem {label_year}: {int(valid.sum())} estudantes avaliados, {int((~valid).sum())} entradas rejeitadas")
print(f"Sinal 'sim' na referência: {reference_flag_rate:.1%}")

perf_rows = performance_checks(metrics, crit, label_year)
display(pd.DataFrame(perf_rows))

# COMMAND ----------

# MAGIC %md ## 3. Operação e drift a partir do log de inferência

# COMMAND ----------

try:
    log = spark.table(config.TABLE_INFERENCE_LOG).toPandas()
except Exception as e:  # tabela ainda não criada (notebook 03 nunca rodou)
    print("inference_log indisponível:", type(e).__name__)
    log = pd.DataFrame(columns=["ts", "status", "sinal_apoio", *features])

# Chamadas externas ao endpoint (cliente REST), da tabela de inferência do AI Gateway, se ativa.
# As chamadas dos notebooks (smoke test, demonstração) são filtradas pelo client_request_id.
try:
    externas = parse_payload_table(spark.table(config.TABLE_ENDPOINT_PAYLOAD).toPandas(),
                                   config.INTERNAL_REQUEST_IDS, features)
    print(f"Chamadas externas na tabela de inferência: {len(externas)}")
    log = pd.concat([log, externas], ignore_index=True)
except Exception as e:
    print("Tabela de inferência do endpoint indisponível (só o inference_log entra):", type(e).__name__)

window_all = recent_window(log, crit["janela_dias"], now)
if len(window_all) and "canal" in window_all.columns:
    display(window_all.groupby(["canal", "status"]).size().reset_index(name="chamadas"))
# As demonstrações do notebook 03 (uma entrada inválida de propósito em cada quatro) não são uso real:
# entram só como contagem informativa, fora dos limites de operação e drift.
window, demo = split_demo_calls(window_all)
print(f"Últimos {crit['janela_dias']} dias: {len(window)} chamadas reais e {len(demo)} de demonstração "
      f"(total no log: {len(log)})")

log_rows = [demo_info_row(len(demo))] + inference_log_checks(window, train, features, reference_flag_rate, crit)
display(pd.DataFrame(log_rows))

# COMMAND ----------

# MAGIC %md ## 4. Relatório e decisão

# COMMAND ----------

rows = perf_rows + log_rows
report = pd.DataFrame(rows)
report["valor"] = pd.to_numeric(report["valor"], errors="coerce").astype(float)
report["limite"] = pd.to_numeric(report["limite"], errors="coerce").astype(float)
report["model_version"] = str(champion.version)
report["ano_origem_rotulo"] = label_year
report["janela_dias"] = int(crit["janela_dias"])
report["ts"] = now.isoformat()
spark.createDataFrame(report).write.mode("append").option("mergeSchema", "true").saveAsTable(config.TABLE_MONITORING)
display(report)

failures = failed_checks(rows)
if failures:
    detail = "; ".join(f"{r['verificacao']}={r['valor']:.3f} (limite {r['limite']})" for r in failures)
    raise RuntimeError(
        f"Monitoramento reprovado em {len(failures)} verificação(ões): {detail}. "
        "Avaliar o modelo e, se necessário, disparar o Job passos_magicos_treino."
    )
print("Monitoramento aprovado: nenhuma verificação conclusiva ultrapassou os limites.")
