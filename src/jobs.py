"""Definição dos Jobs da Databricks (Lakeflow Jobs), versionada no Git.

* passos_magicos_treino: sob demanda. 01 dados/features -> 02 treino/gate -> 03 registro/deploy seguro.
  Parâmetro simular_falha (nao/sim): força a reprovação do smoke test para demonstrar o rollback.
* passos_magicos_monitoramento: mensal. 04 monitoramento; falha (e notifica) se um limite for ultrapassado.

Não há re-treino automático: quando o monitoramento falha, uma pessoa avalia e dispara o Job de treino,
que passa de novo pelo quality gate. Notificações por e-mail são configuradas na tela do Job (nenhum
e-mail no repositório). Sem cluster nas tarefas: rodam no compute serverless.
"""
from __future__ import annotations

from databricks.sdk.service import jobs

TRAINING_JOB = "passos_magicos_treino"
MONITORING_JOB = "passos_magicos_monitoramento"
# Dia 1 de cada mês, 8h (Quartz: segundo minuto hora dia-do-mês mês dia-da-semana)
MONITORING_CRON = "0 0 8 1 * ?"
TIMEZONE = "America/Sao_Paulo"
TAGS = {"projeto": "passos_magicos", "datathon": "fase5"}
# Parâmetro do Job de treino, repassado ao widget de mesmo nome do notebook 03
TRAINING_PARAMETERS = [jobs.JobParameterDefinition(name="simular_falha", default="nao")]


def notebooks_dir(repo_root: str) -> str:
    """Caminho dos notebooks no workspace, no formato aceito pelo Jobs (/Users/..., sem /Workspace)."""
    root = repo_root.rstrip("/")
    if root.startswith("/Workspace/"):
        root = root[len("/Workspace"):]
    return f"{root}/notebooks"


def _notebook(nb_dir: str, name: str) -> jobs.NotebookTask:
    return jobs.NotebookTask(notebook_path=f"{nb_dir}/{name}", source=jobs.Source.WORKSPACE)


def job_definitions(repo_root: str) -> dict[str, dict]:
    """Argumentos de jobs.create / JobSettings de cada Job, por nome."""
    nb = notebooks_dir(repo_root)
    training_tasks = [
        jobs.Task(
            task_key="t01_dados_e_features",
            description="Bronze -> silver -> gold e verificações de qualidade",
            notebook_task=_notebook(nb, "01_data_quality_and_features"),
            max_retries=1, min_retry_interval_millis=60_000, timeout_seconds=3600,
        ),
        jobs.Task(
            task_key="t02_treino_e_avaliacao",
            description="Baselines e candidatos no MLflow, quality gate, análise de erros",
            depends_on=[jobs.TaskDependency(task_key="t01_dados_e_features")],
            notebook_task=_notebook(nb, "02_train_and_evaluate"),
            max_retries=1, min_retry_interval_millis=60_000, timeout_seconds=3600,
        ),
        jobs.Task(
            task_key="t03_registro_deploy_inferencia",
            description="Registro no UC; se aprovado: endpoint -> smoke test -> @champion (ou rollback)",
            depends_on=[jobs.TaskDependency(task_key="t02_treino_e_avaliacao")],
            notebook_task=_notebook(nb, "03_register_and_inference"),
            max_retries=0,  # uma nova tentativa registraria outra versão do modelo
            # O serverless refaz tarefas que falharam por conta própria ("auto-otimização"), mesmo com
            # max_retries=0: no teste do rollback (28/12/2026) o t03 rodou 2 vezes e registrou v6 e v7.
            disable_auto_optimization=True,
            timeout_seconds=5400,
        ),
    ]
    monitoring_tasks = [
        jobs.Task(
            task_key="t04_monitoramento",
            description="Desempenho do @champion por trajetória, log de inferência e drift",
            notebook_task=_notebook(nb, "04_monitoring"),
            max_retries=0, timeout_seconds=1800,
        ),
    ]
    return {
        TRAINING_JOB: dict(
            name=TRAINING_JOB,
            description="Pipeline de treino sob demanda: dados -> features -> treino -> gate -> registro -> deploy.",
            tasks=training_tasks, max_concurrent_runs=1, tags=TAGS, parameters=TRAINING_PARAMETERS,
        ),
        MONITORING_JOB: dict(
            name=MONITORING_JOB,
            description="Monitoramento mensal do @champion. Falha quando um limite de docs/monitoring_plan.md "
                        "é ultrapassado; o re-treino é decidido por uma pessoa.",
            tasks=monitoring_tasks, max_concurrent_runs=1, tags=TAGS,
            schedule=jobs.CronSchedule(quartz_cron_expression=MONITORING_CRON, timezone_id=TIMEZONE,
                                       pause_status=jobs.PauseStatus.UNPAUSED),
        ),
    }
