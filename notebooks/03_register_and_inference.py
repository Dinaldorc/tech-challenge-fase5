# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 — Registro, deploy, inferência e monitoramento
# MAGIC
# MAGIC 1. Localiza o run mais recente do notebook 02 e lê o resultado do quality gate.
# MAGIC 2. Registra o modelo no Unity Catalog e só atribui o alias `champion` se o gate passou.
# MAGIC 3. Cria/atualiza o endpoint de Model Serving (se disponível no workspace).
# MAGIC 4. Inferência com entrada válida e inválida — via endpoint ou, se indisponível, via `pyfunc` (fallback documentado).
# MAGIC 5. Registra as previsões em `inference_log` e calcula drift (PSI).

# COMMAND ----------

import json
import os
import sys
from datetime import datetime, timedelta, timezone

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
# Descarta versões do src/ já carregadas nesta sessão: depois de um Pull no Git folder, o import
# passa a ler os arquivos atualizados do disco sem precisar reiniciar o Python.
for _mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_mod]

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src import config
from src.features import temporal_split
from src.monitoring import drift_report

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# COMMAND ----------

# MAGIC %md ## 1. Run de origem e quality gate

# COMMAND ----------

exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
runs = mlflow.search_runs([exp.experiment_id], filter_string="tags.quality_gate != ''",
                          order_by=["start_time DESC"], max_results=1)
run_id = runs.iloc[0]["run_id"]
gate = mlflow.artifacts.load_dict(f"runs:/{run_id}/quality_gate_result.json")
print("run_id:", run_id)
display(pd.DataFrame(gate["checks"]))
for name, checks in gate.get("fallback_checks", {}).items():
    print(f"Critérios absolutos — {name}:")
    display(pd.DataFrame(checks))
print("Modelo:", gate.get("model"), "| Promovido:", "SIM" if gate["passed"] else "NÃO", "|", gate.get("rule"))

# COMMAND ----------

# MAGIC %md ## 2. Registro no Unity Catalog

# COMMAND ----------

# MLflow 3: o modelo tem identificador próprio (models:/m-...), gravado pelo notebook 02
model_uri = gate.get("model_uri") or f"runs:/{run_id}/model"
mv = mlflow.register_model(model_uri, config.MODEL_NAME)
client.set_model_version_tag(config.MODEL_NAME, mv.version, "quality_gate", "passed" if gate["passed"] else "failed")
client.set_model_version_tag(config.MODEL_NAME, mv.version, "source_run_id", run_id)
client.set_model_version_tag(config.MODEL_NAME, mv.version, "model", str(gate.get("model")))
client.set_model_version_tag(config.MODEL_NAME, mv.version, "promotion_rule", str(gate.get("rule")))

if gate["passed"]:
    client.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, mv.version)
    print(f"{config.MODEL_NAME} v{mv.version} promovido a @{config.CHAMPION_ALIAS}")
else:
    print(f"v{mv.version} registrada mas NÃO promovida (gate reprovado). @champion permanece onde estava.")

champion = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
print("Versão champion:", champion.version)

# COMMAND ----------

# MAGIC %md ## 3. Deploy — Model Serving

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

w = WorkspaceClient()
served = ServedEntityInput(entity_name=config.MODEL_NAME, entity_version=champion.version,
                           workload_size="Small", scale_to_zero_enabled=True)
SERVING_OK = False
try:
    existing = [e.name for e in w.serving_endpoints.list()]
    if config.SERVING_ENDPOINT_NAME in existing:
        w.serving_endpoints.update_config_and_wait(name=config.SERVING_ENDPOINT_NAME, served_entities=[served],
                                                   timeout=timedelta(minutes=40))
    else:
        # a criação do endpoint costuma levar de 10 a 20 minutos
        w.serving_endpoints.create_and_wait(
            name=config.SERVING_ENDPOINT_NAME,
            config=EndpointCoreConfigInput(name=config.SERVING_ENDPOINT_NAME, served_entities=[served]),
            timeout=timedelta(minutes=40),
        )
    SERVING_OK = True
    print("Endpoint pronto:", config.SERVING_ENDPOINT_NAME)
except Exception as e:
    print("Não foi possível usar o Model Serving — usando fallback pyfunc (não é deploy em endpoint).")
    print("Motivo:", type(e).__name__, e)

# COMMAND ----------

# MAGIC %md ## 4. Inferência (entrada válida + entrada inválida)

# COMMAND ----------

gold = spark.table(config.TABLE_FEATURES).toPandas()
features = mlflow.models.get_model_info(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}") \
    .signature.inputs.input_names()
_, test = temporal_split(gold)

# Exemplos reais do teste (só as features, sem identificador): um com INDE baixo, para a demonstração
# mostrar um caso sinalizado, e dois com INDE mais alto
low = test[test["inde"] < 6.0].head(1)
high = test[test["inde"] >= 6.0].head(2)
valid_rows = pd.concat([low, high])[features].astype(float).reset_index(drop=True)
invalid_rows = pd.DataFrame([{**valid_rows.iloc[0].to_dict(), "inde": 42.0}])  # fora da faixa [0, 10]
payload = pd.concat([valid_rows, invalid_rows], ignore_index=True)
display(payload)


def score(df: pd.DataFrame) -> pd.DataFrame:
    if SERVING_OK:
        resp = w.serving_endpoints.query(name=config.SERVING_ENDPOINT_NAME,
                                         dataframe_records=json.loads(df.to_json(orient="records")))
        return pd.DataFrame(resp.predictions)
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    return model.predict(df)


result = score(payload)
display(pd.concat([payload, result], axis=1))

# COMMAND ----------

# MAGIC %md ## 5. Log de inferência e drift

# COMMAND ----------

log = pd.concat([payload, result], axis=1)
log["model_version"] = str(champion.version)
log["canal"] = "endpoint" if SERVING_OK else "pyfunc_fallback"
log["ts"] = datetime.now(timezone.utc).isoformat()
# texto como object com None (null no Spark); evita o tipo "string" do pandas, que o Spark pode recusar
for col in ["status", "erros", "sinal_apoio", "faixa", "aviso"]:
    log[col] = log[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
spark.createDataFrame(log) \
    .write.mode("append").option("mergeSchema", "true").saveAsTable(config.TABLE_INFERENCE_LOG)

train, test = temporal_split(gold)
display(drift_report(train, test, features))
