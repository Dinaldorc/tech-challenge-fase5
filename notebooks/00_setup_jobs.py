# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 — Criação dos Jobs (orquestração)
# MAGIC
# MAGIC Cria ou atualiza os dois Jobs definidos em `src/jobs.py` (definição versionada no Git):
# MAGIC
# MAGIC | Job | Disparo | Tarefas |
# MAGIC |---|---|---|
# MAGIC | `passos_magicos_treino` | sob demanda (**Run now**) | 01 dados/features → 02 treino/gate → 03 registro/deploy/inferência |
# MAGIC | `passos_magicos_monitoramento` | mensal, dia 1 às 8h (Brasília) | 04 monitoramento |
# MAGIC
# MAGIC * Rodar uma vez; rodar de novo só atualiza os Jobs (não duplica).
# MAGIC * Os Jobs leem os notebooks deste Git folder: dê **Pull** antes de disparar uma execução.
# MAGIC * Não há re-treino automático: se o monitoramento falhar, uma pessoa avalia e dispara o Job de treino,
# MAGIC   que passa de novo pelo quality gate.
# MAGIC * Notificação por e-mail: configurar na tela do Job (Job notifications), não no código.

# COMMAND ----------

import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
for _mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_mod]

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.jobs import JobSettings

from src.jobs import job_definitions

w = WorkspaceClient()
host = w.config.host.rstrip("/")

# COMMAND ----------

for name, spec in job_definitions(repo_root).items():
    existing = list(w.jobs.list(name=name))
    if existing:
        job_id = existing[0].job_id
        w.jobs.reset(job_id=job_id, new_settings=JobSettings(**spec))
        action = "atualizado"
    else:
        job_id = w.jobs.create(**spec).job_id
        action = "criado"
    tasks = " -> ".join(t.task_key for t in spec["tasks"])
    schedule = spec["schedule"].quartz_cron_expression if "schedule" in spec else "sob demanda"
    print(f"{name}: {action} (job_id {job_id}) | {tasks} | disparo: {schedule}")
    print(f"  {host}/jobs/{job_id}")
