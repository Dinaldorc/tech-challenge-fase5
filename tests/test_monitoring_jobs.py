"""Testes das verificações do Job mensal de monitoramento e da definição dos Jobs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.jobs import MONITORING_JOB, TRAINING_JOB, job_definitions, notebooks_dir  # noqa: E402
from src.monitoring import (  # noqa: E402
    failed_checks,
    inference_log_checks,
    performance_checks,
    recent_window,
)

CRIT = {**config.MONITORING, "min_registros": 30}
RNG = np.random.default_rng(0)
REFERENCE = pd.DataFrame({"inde": RNG.normal(7.0, 1.0, 500)})


def _log(n, pct_erro=0.0, pct_sim=0.25, inde_mean=7.0):
    n_err = int(round(n * pct_erro))
    status = ["erro"] * n_err + ["ok"] * (n - n_err)
    ok_idx = range(n_err, n)
    sinal = [None] * n
    for k, i in enumerate(ok_idx):
        sinal[i] = "sim" if k < int(round(len(ok_idx) * pct_sim)) else "nao"
    return pd.DataFrame({"status": status, "sinal_apoio": sinal, "inde": RNG.normal(inde_mean, 1.0, n)})


def _by_name(rows):
    return {r["verificacao"]: r for r in rows}


def test_log_pequeno_e_amostra_insuficiente_nao_falha():
    # o log de demonstração do notebook 03 tem 25% de entradas inválidas de propósito
    rows = _by_name(inference_log_checks(_log(8, pct_erro=0.25), REFERENCE, ["inde"], 0.25, CRIT))
    assert rows["chamadas_na_janela"]["valor"] == 8
    assert rows["pct_rejeitadas"]["status"] == "amostra_insuficiente"
    assert rows["psi_inde"]["status"] == "amostra_insuficiente"
    assert not failed_checks(list(rows.values()))


def test_log_estavel_passa():
    rows = inference_log_checks(_log(300, pct_erro=0.02), REFERENCE, ["inde"], 0.25, CRIT)
    assert not failed_checks(rows)
    assert _by_name(rows)["psi_inde"]["status"] in {"ok", "atencao"}


def test_log_com_drift_rejeicao_e_sinal_alto_falha():
    rows = _by_name(inference_log_checks(_log(300, pct_erro=0.2, pct_sim=0.8, inde_mean=4.5),
                                         REFERENCE, ["inde"], 0.25, CRIT))
    assert rows["pct_rejeitadas"]["status"] == "falha"
    assert rows["razao_pct_sinal_sim"]["status"] == "falha"
    assert rows["psi_inde"]["status"] == "falha"


def test_desempenho_por_trajetoria():
    ok = performance_checks({"pr_auc": 0.55, "recall": 0.73, "recall_queda": 0.62, "recall_permanece": 1.0},
                            CRIT, 2024)
    assert not failed_checks(ok)
    ruim = _by_name(performance_checks(
        {"pr_auc": 0.55, "recall": 0.73, "recall_queda": 0.40, "recall_permanece": float("nan")}, CRIT, 2024))
    assert ruim["recall_queda"]["status"] == "falha"
    assert ruim["recall_permanece"]["status"] == "amostra_insuficiente"


def test_janela_de_dias():
    now = pd.Timestamp("2027-02-01", tz="UTC")
    log = pd.DataFrame({"ts": ["2027-01-20T10:00:00+00:00", "2026-11-01T10:00:00+00:00"]})
    assert len(recent_window(log, 30, now)) == 1


def test_definicao_dos_jobs():
    defs = job_definitions("/Workspace/Users/alguem/tech-challenge-fase5")
    treino, monit = defs[TRAINING_JOB], defs[MONITORING_JOB]
    assert notebooks_dir("/Workspace/Users/alguem/repo/") == "/Users/alguem/repo/notebooks"

    keys = [t.task_key for t in treino["tasks"]]
    assert keys == ["t01_dados_e_features", "t02_treino_e_avaliacao", "t03_registro_deploy_inferencia"]
    deps = {t.task_key: [d.task_key for d in (t.depends_on or [])] for t in treino["tasks"]}
    assert deps == {"t01_dados_e_features": [], "t02_treino_e_avaliacao": ["t01_dados_e_features"],
                    "t03_registro_deploy_inferencia": ["t02_treino_e_avaliacao"]}
    assert treino["tasks"][0].notebook_task.notebook_path == \
        "/Users/alguem/tech-challenge-fase5/notebooks/01_data_quality_and_features"
    assert treino["tasks"][2].max_retries == 0  # nova tentativa registraria outra versão
    assert treino["tasks"][2].disable_auto_optimization is True  # serverless não refaz o t03 sozinho
    assert "schedule" not in treino  # treino é sob demanda

    assert monit["schedule"].quartz_cron_expression == "0 0 8 1 * ?"  # dia 1 de cada mês, 8h
    assert monit["schedule"].timezone_id == "America/Sao_Paulo"
    assert monit["tasks"][0].notebook_task.notebook_path.endswith("/notebooks/04_monitoring")
    for spec in defs.values():
        assert spec["max_concurrent_runs"] == 1
        assert all(t.new_cluster is None and t.existing_cluster_id is None for t in spec["tasks"])  # serverless


def test_tabela_de_inferencia_do_endpoint():
    import json as _json

    from src.monitoring import parse_payload_table

    pred = lambda s, f: {"status": s, "sinal_apoio": f, "faixa": "media", "probabilidade": 0.2}  # noqa: E731
    payload = pd.DataFrame([
        {"client_request_id": None, "request_time": "2027-01-05T10:00:00Z", "status_code": 200,
         "request": _json.dumps({"dataframe_records": [{"inde": 5.4}, {"inde": 42}]}),
         "response": _json.dumps({"predictions": [pred("ok", "sim"), pred("erro", None)]})},
        {"client_request_id": "smoke_test", "request_time": "2027-01-05T10:01:00Z", "status_code": 200,
         "request": _json.dumps({"dataframe_records": [{"inde": 7.0}]}),
         "response": _json.dumps({"predictions": [pred("ok", "nao")]})},
        {"client_request_id": "app", "request_time": "2027-01-05T10:02:00Z", "status_code": 200,
         "request": _json.dumps({"dataframe_split": {"columns": ["inde"], "data": [[8.1]]}}),
         "response": _json.dumps({"predictions": [pred("ok", "nao")]})},
        {"client_request_id": None, "request_time": "2027-01-05T10:03:00Z", "status_code": 503,
         "request": "{}", "response": None},
    ])
    out = parse_payload_table(payload, ("smoke_test", "demo_nb03"), ["inde"])
    assert out["status"].tolist() == ["ok", "erro", "ok", "falha_http"]
    assert out["inde"].tolist()[:3] == [5.4, 42.0, 8.1]
    assert (out["canal"] == "endpoint_externo").all()
    assert len(recent_window(out, 30, pd.Timestamp("2027-01-10", tz="UTC"))) == 4


def test_demonstracao_fica_fora_dos_limites():
    from src.monitoring import split_demo_calls

    log = pd.DataFrame({
        "canal": ["endpoint", "pyfunc_fallback", "endpoint", "endpoint_externo", "endpoint"],
        "origem": [None, None, "demonstracao", None, "real"],
        "status": ["erro", "ok", "erro", "ok", "ok"],
    })
    real, demo = split_demo_calls(log)
    assert len(demo) == 3  # 2 linhas antigas do notebook 03 (sem origem) + 1 marcada
    assert real["canal"].tolist() == ["endpoint_externo", "endpoint"]
    real2, demo2 = split_demo_calls(pd.DataFrame({"status": ["ok"]}))  # log sem canal nem origem
    assert len(real2) == 1 and demo2.empty
