# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 — Registro, deploy seguro, inferência e monitoramento
# MAGIC
# MAGIC 1. Lê o run do notebook 02 (task value `run_id` no Job; fora do Job, o run mais recente) e o quality gate.
# MAGIC 2. Registra a versão no Unity Catalog, com tags de origem.
# MAGIC 3. **Deploy seguro** (só se o gate passou): a nova versão vai para o endpoint → smoke test →
# MAGIC    só então `@anterior` ← champion atual e `@champion` ← nova versão. Se o smoke test falhar, o endpoint
# MAGIC    volta para o champion, a versão recebe as tags `deploy_status=rollback` e `rollback_motivo` e o Job falha.
# MAGIC    O parâmetro `simular_falha=sim` força essa falha, para demonstrar o rollback.
# MAGIC 4. Inferência com entrada válida e inválida no endpoint (fallback `pyfunc` documentado se não houver endpoint).
# MAGIC 5. Registra as previsões em `inference_log` e calcula drift (PSI).

# COMMAND ----------

import os
import sys
from datetime import datetime, timezone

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
from src.deploy import (deploy_version, enable_inference_table, endpoint_smoke, query_endpoint,
                        safe_deploy, served_versions)
from src.features import temporal_split
from src.monitoring import drift_report

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

dbutils.widgets.dropdown("simular_falha", "nao", ["nao", "sim"], "Simular falha no smoke test")
SIMULAR_FALHA = dbutils.widgets.get("simular_falha") == "sim"
print("simular_falha:", SIMULAR_FALHA)

# COMMAND ----------

# MAGIC %md ## 1. Run de origem e quality gate

# COMMAND ----------

# No Job, o notebook 02 publica o run_id do modelo final (task value); assim o 03 usa exatamente o run
# daquela execução. Rodando o notebook sozinho, cai na busca pelo run mais recente com quality gate.
try:
    run_id = dbutils.jobs.taskValues.get(taskKey="t02_treino_e_avaliacao", key="run_id",
                                         default="", debugValue="")
except Exception:
    run_id = ""
origem = "task value do Job"
if not run_id:
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    runs = mlflow.search_runs([exp.experiment_id], filter_string="tags.quality_gate != ''",
                              order_by=["start_time DESC"], max_results=1)
    run_id, origem = runs.iloc[0]["run_id"], "run mais recente com quality gate"
gate = mlflow.artifacts.load_dict(f"runs:/{run_id}/quality_gate_result.json")
print("run_id:", run_id, f"({origem})")
display(pd.DataFrame(gate["checks"]))
for name, checks in gate.get("fallback_checks", {}).items():
    print(f"Critérios absolutos — {name}:")
    display(pd.DataFrame(checks))
print("Modelo:", gate.get("model"), "| Aprovado no gate:", "SIM" if gate["passed"] else "NÃO", "|", gate.get("rule"))

# COMMAND ----------

# MAGIC %md ## 2. Registro no Unity Catalog

# COMMAND ----------

# MLflow 3: o modelo tem identificador próprio (models:/m-...), gravado pelo notebook 02
model_uri = gate.get("model_uri") or f"runs:/{run_id}/model"
mv = mlflow.register_model(model_uri, config.MODEL_NAME)
new_version = str(mv.version)
for key, value in {"quality_gate": "passed" if gate["passed"] else "failed", "source_run_id": run_id,
                   "model": str(gate.get("model")), "promotion_rule": str(gate.get("rule"))}.items():
    client.set_model_version_tag(config.MODEL_NAME, new_version, key, value)


def alias_version(alias):
    try:
        return str(client.get_model_version_by_alias(config.MODEL_NAME, alias).version)
    except Exception:
        return None


champion_before = alias_version(config.CHAMPION_ALIAS)
print(f"Registrada v{new_version} | @champion atual: v{champion_before}")

# COMMAND ----------

# MAGIC %md ## 3. Deploy seguro — endpoint → smoke test → @champion (ou rollback)

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
gold = spark.table(config.TABLE_FEATURES).toPandas()
features = mlflow.models.get_model_info(f"models:/{config.MODEL_NAME}/{new_version}").signature.inputs.input_names()
_, test = temporal_split(gold)

# Exemplos reais do teste (só as features, sem identificador): um com INDE baixo, para a demonstração
# mostrar um caso sinalizado, e dois com INDE mais alto; e uma linha inválida (INDE fora de [0, 10])
low = test[test["inde"] < 6.0].head(1)
high = test[test["inde"] >= 6.0].head(2)
valid_rows = pd.concat([low, high])[features].astype(float).reset_index(drop=True)
invalid_rows = pd.DataFrame([{**valid_rows.iloc[0].to_dict(), "inde": 42.0}])


def set_alias(alias, version):
    client.set_registered_model_alias(config.MODEL_NAME, alias, version)
    print(f"@{alias} -> v{version}")


def tag(version, key, value):
    client.set_model_version_tag(config.MODEL_NAME, version, key, value)


def deploy(version):
    print(f"Endpoint {config.SERVING_ENDPOINT_NAME}: servindo v{version} (pode levar alguns minutos)...")
    deploy_version(w, config.SERVING_ENDPOINT_NAME, config.MODEL_NAME, version)


if gate["passed"]:
    result = safe_deploy(new_version, champion_before, deploy=deploy,
                         smoke=endpoint_smoke(w, config.SERVING_ENDPOINT_NAME, valid_rows, invalid_rows,
                                              simulate_failure=SIMULAR_FALHA),
                         set_alias=set_alias, tag=tag)
    if result.checks:
        display(pd.DataFrame(result.checks))
    print("Resultado do deploy:", result.status, "| @champion:", f"v{result.champion_after}",
          "| motivo:" if result.reason else "", result.reason)
    if result.status == "rollback":
        raise RuntimeError(
            f"Smoke test reprovou a v{new_version} ({result.reason}). Endpoint revertido para "
            f"v{result.champion_before}; @champion não mudou. Veja as tags da versão no Unity Catalog.")
else:
    tag(new_version, "deploy_status", "nao_promovido")
    print(f"v{new_version} registrada mas NÃO promovida (gate reprovado). @champion e endpoint não mudam.")

champion = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
anterior = alias_version(config.PREVIOUS_ALIAS)
print(f"@champion: v{champion.version} | @anterior: v{anterior}")

try:
    SERVING_OK = served_versions(w, config.SERVING_ENDPOINT_NAME) == [str(champion.version)]
except Exception as e:
    SERVING_OK = False
    print("Endpoint indisponível — inferência via fallback pyfunc (não é deploy em endpoint).", type(e).__name__, e)
print("Endpoint servindo o champion:", SERVING_OK)
if SERVING_OK:
    # grava também as chamadas externas (cliente REST), lidas pelo notebook 04
    print(enable_inference_table(w, config.SERVING_ENDPOINT_NAME, config.CATALOG, config.SCHEMA,
                                 config.INFERENCE_TABLE_PREFIX))

# COMMAND ----------

# MAGIC %md ## 4. Inferência (entrada válida + entrada inválida)

# COMMAND ----------

# a demonstração usa as features do @champion (pode ser outra versão, se o gate reprovou a nova)
features = mlflow.models.get_model_info(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}") \
    .signature.inputs.input_names()
demo = pd.concat([low, high])[features].astype(float).reset_index(drop=True)
payload = pd.concat([demo, pd.DataFrame([{**demo.iloc[0].to_dict(), "inde": 42.0}])], ignore_index=True)
display(payload)


def score(df: pd.DataFrame) -> pd.DataFrame:
    if SERVING_OK:
        # client_request_id separa a demonstração das chamadas externas na tabela de inferência
        return query_endpoint(w, config.SERVING_ENDPOINT_NAME, df, request_id="demo_nb03")
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    return model.predict(df)


preds = score(payload)
display(pd.concat([payload, preds], axis=1))

# COMMAND ----------

# MAGIC %md ## 5. Log de inferência e drift

# COMMAND ----------

log = pd.concat([payload, preds], axis=1)
log["model_version"] = str(champion.version)
log["canal"] = "endpoint" if SERVING_OK else "pyfunc_fallback"
# demonstração (inclui uma entrada inválida de propósito): o notebook 04 não conta nos limites
log["origem"] = "demonstracao"
log["ts"] = datetime.now(timezone.utc).isoformat()
# texto como object com None (null no Spark); evita o tipo "string" do pandas, que o Spark pode recusar
for col in ["status", "erros", "sinal_apoio", "faixa", "aviso", "origem"]:
    log[col] = log[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
spark.createDataFrame(log) \
    .write.mode("append").option("mergeSchema", "true").saveAsTable(config.TABLE_INFERENCE_LOG)

train, _ = temporal_split(gold)
display(drift_report(train, test, features))
