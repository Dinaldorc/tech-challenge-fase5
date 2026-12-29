# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 — Rollback manual do modelo em produção
# MAGIC
# MAGIC Use quando o monitoramento (notebook 04) ou a equipe pedagógica apontar problema no `@champion`.
# MAGIC
# MAGIC 1. Alvo: a versão do widget `versao` ou, se vazio, o alias `@anterior`.
# MAGIC 2. O endpoint passa a servir o alvo e passa pelo mesmo smoke test do deploy.
# MAGIC 3. Só então `@anterior` ← champion atual e `@champion` ← alvo. Se o smoke test falhar, o endpoint volta
# MAGIC    para o champion atual e nada muda nos aliases.
# MAGIC 4. O motivo (widget `motivo`) fica registrado nas tags das duas versões.
# MAGIC
# MAGIC O rollback automático (smoke test reprovado no deploy) acontece no notebook 03; este é o caminho manual.

# COMMAND ----------

import os
import sys
from datetime import datetime, timezone

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
for _mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_mod]

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient

from src import config
from src.deploy import deploy_version, endpoint_smoke, rollback_target, safe_deploy
from src.features import temporal_split

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
w = WorkspaceClient()

dbutils.widgets.text("versao", "", "Versão alvo (vazio = @anterior)")
dbutils.widgets.text("motivo", "", "Motivo do rollback (obrigatório)")
motivo = dbutils.widgets.get("motivo").strip()
if not motivo:
    raise ValueError("Informe o motivo do rollback no widget 'motivo'.")


def alias_version(alias):
    try:
        return str(client.get_model_version_by_alias(config.MODEL_NAME, alias).version)
    except Exception:
        return None


champion = alias_version(config.CHAMPION_ALIAS)
anterior = alias_version(config.PREVIOUS_ALIAS)
alvo = rollback_target(champion, anterior, dbutils.widgets.get("versao"))
print(f"@champion: v{champion} | @anterior: v{anterior} | alvo do rollback: v{alvo} | motivo: {motivo}")

# COMMAND ----------

gold = spark.table(config.TABLE_FEATURES).toPandas()
features = mlflow.models.get_model_info(f"models:/{config.MODEL_NAME}/{alvo}").signature.inputs.input_names()
_, test = temporal_split(gold)
valid_rows = test[features].astype(float).head(3).reset_index(drop=True)
invalid_rows = pd.DataFrame([{**valid_rows.iloc[0].to_dict(), "inde": 42.0}])


def set_alias(alias, version):
    client.set_registered_model_alias(config.MODEL_NAME, alias, version)
    print(f"@{alias} -> v{version}")


def tag(version, key, value):
    client.set_model_version_tag(config.MODEL_NAME, version, key, value)


def deploy(version):
    print(f"Endpoint {config.SERVING_ENDPOINT_NAME}: servindo v{version}...")
    deploy_version(w, config.SERVING_ENDPOINT_NAME, config.MODEL_NAME, version)


result = safe_deploy(alvo, champion, deploy=deploy,
                     smoke=endpoint_smoke(w, config.SERVING_ENDPOINT_NAME, valid_rows, invalid_rows),
                     set_alias=set_alias, tag=tag)
display(pd.DataFrame(result.checks))
if result.status != "promovido":
    raise RuntimeError(f"Rollback para v{alvo} reprovado no smoke test ({result.reason}); "
                       f"endpoint mantido em v{champion}.")

agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
tag(alvo, "rollback_manual", f"{agora} | {motivo}"[:250])
if champion:
    tag(champion, "retirado_em", f"{agora} | {motivo}"[:250])
print(f"Rollback concluído: @champion v{champion} -> v{alvo}; @anterior = v{champion}.")
