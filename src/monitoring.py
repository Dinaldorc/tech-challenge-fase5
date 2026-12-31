"""Sinais de monitoramento: drift de features (PSI) e resumo do log de inferência."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

PSI_ALERT = 0.2  # > 0.2: mudança relevante de distribuição
PSI_WARN = 0.1


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna().to_numpy()
    cur = current.dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for f in features:
        value = psi(reference[f], current[f])
        status = "alerta" if value > PSI_ALERT else "atencao" if value > PSI_WARN else "ok"
        rows.append(
            {
                "feature": f,
                "psi": round(value, 4),
                "status": status,
                "pct_nulos_ref": round(reference[f].isna().mean() * 100, 2),
                "pct_nulos_atual": round(current[f].isna().mean() * 100, 2),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Verificações do Job mensal de monitoramento (notebook 04)
# Cada verificação vira uma linha: grupo, verificacao, valor, limite, status, detalhe.
# status: ok | atencao | falha | amostra_insuficiente | info. Só "falha" faz o Job falhar.
# ---------------------------------------------------------------------------
def _row(grupo, verificacao, valor, limite, status, detalhe=""):
    return {"grupo": grupo, "verificacao": verificacao,
            "valor": None if valor is None or (isinstance(valor, float) and np.isnan(valor)) else float(valor),
            "limite": None if limite is None else float(limite), "status": status, "detalhe": detalhe}


DEMO_ORIGIN = "demonstracao"
NOTEBOOK_CHANNELS = ("endpoint", "pyfunc_fallback")  # canais usados pelo notebook 03


def split_demo_calls(log: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa (chamadas reais, chamadas de demonstração dos notebooks).

    Demonstração: origem == "demonstracao" ou, nas linhas gravadas antes da coluna origem existir,
    canal do notebook 03. As demonstrações incluem uma entrada inválida de propósito e não podem
    entrar nos limites de operação e drift.
    """
    origem = log["origem"] if "origem" in log.columns else pd.Series(None, index=log.index, dtype=object)
    canal = log["canal"] if "canal" in log.columns else pd.Series(None, index=log.index, dtype=object)
    demo = (origem == DEMO_ORIGIN) | (origem.isna() & canal.isin(NOTEBOOK_CHANNELS))
    return log[~demo].reset_index(drop=True), log[demo].reset_index(drop=True)


def demo_info_row(n_demo: int) -> dict:
    return _row("operacao", "chamadas_demonstracao", n_demo, None, "info",
                "chamadas dos notebooks, fora dos limites de operação e drift")


def recent_window(log: pd.DataFrame, days: int, now: pd.Timestamp, ts_col: str = "ts") -> pd.DataFrame:
    """Linhas do log de inferência dos últimos `days` dias."""
    ts = pd.to_datetime(log[ts_col], utc=True, errors="coerce")
    return log[ts >= now - pd.Timedelta(days=days)].reset_index(drop=True)


def _records(request) -> list[dict]:
    """Linhas de entrada de um corpo de requisição do Model Serving (dataframe_records ou dataframe_split)."""
    body = json.loads(request) if isinstance(request, str) else (request or {})
    if "dataframe_records" in body:
        return list(body["dataframe_records"])
    if "dataframe_split" in body:
        split = body["dataframe_split"]
        return [dict(zip(split["columns"], row)) for row in split["data"]]
    return []


def parse_payload_table(payload: pd.DataFrame, internal_ids=(), features: list[str] | None = None) -> pd.DataFrame:
    """Converte a tabela de inferência do endpoint (uma linha por requisição, JSON) no formato do inference_log.

    Uma linha por registro pontuado, com ts, canal, status, sinal_apoio, faixa e as features. Requisições
    com HTTP != 200 viram uma linha com status "falha_http" (falha do serviço, não rejeição de entrada).
    Chamadas cujo client_request_id está em internal_ids (smoke test e demonstração) são descartadas.
    """
    rows = []
    for _, req in payload.iterrows():
        if req.get("client_request_id") in internal_ids:
            continue
        base = {"ts": req.get("request_time"), "canal": "endpoint_externo"}
        if req.get("status_code") != 200:
            rows.append({**base, "status": "falha_http"})
            continue
        try:
            inputs = _records(req.get("request"))
            preds = (json.loads(req["response"]) if isinstance(req.get("response"), str) else req.get("response") or {})
            preds = preds.get("predictions", [])
        except (ValueError, KeyError, TypeError):
            rows.append({**base, "status": "falha_http"})
            continue
        for x, y in zip(inputs, preds):
            row = {**base, **{k: y.get(k) for k in ("status", "sinal_apoio", "faixa", "probabilidade")}}
            for f in features or x.keys():
                row[f] = pd.to_numeric(x.get(f), errors="coerce")
            rows.append(row)
    cols = ["ts", "canal", "status", "sinal_apoio", "faixa", "probabilidade", *(features or [])]
    out = pd.DataFrame(rows)
    return out.reindex(columns=list(dict.fromkeys([*cols, *out.columns])))


def inference_log_checks(log: pd.DataFrame, reference: pd.DataFrame, features: list[str],
                         reference_flag_rate: float, criteria: dict) -> list[dict]:
    """Sinais operacionais e de drift a partir do log de inferência (sem rótulo).

    Com menos de criteria["min_registros"] linhas, as verificações não são conclusivas e ficam como
    "amostra_insuficiente" (ex.: só as chamadas de demonstração do notebook 03).
    """
    n = len(log)
    min_n = criteria["min_registros"]
    rows = [_row("operacao", "chamadas_na_janela", n, None, "info")]
    if n < min_n:
        rows.append(_row("operacao", "pct_rejeitadas", None, criteria["max_pct_rejeitadas"],
                         "amostra_insuficiente", f"{n} chamadas < {min_n}"))
    else:
        pct = float((log["status"] == "erro").mean())
        rows.append(_row("operacao", "pct_rejeitadas", pct, criteria["max_pct_rejeitadas"],
                         "falha" if pct > criteria["max_pct_rejeitadas"] else "ok"))

    ok = log[log["status"] == "ok"]
    if len(ok) < min_n:
        rows.append(_row("operacao", "razao_pct_sinal_sim", None, criteria["razao_max_sinal"],
                         "amostra_insuficiente", f"{len(ok)} previsões válidas < {min_n}"))
        for f in features:
            rows.append(_row("drift", f"psi_{f}", None, PSI_ALERT, "amostra_insuficiente",
                             f"{len(ok)} previsões válidas < {min_n}"))
        return rows

    flag_rate = float((ok["sinal_apoio"] == "sim").mean())
    ratio = flag_rate / reference_flag_rate if reference_flag_rate > 0 else float("nan")
    lim = criteria["razao_max_sinal"]
    rows.append(_row("operacao", "razao_pct_sinal_sim", ratio, lim,
                     "falha" if ratio > lim or ratio < 1 / lim else "ok",
                     f"{flag_rate:.1%} no log vs {reference_flag_rate:.1%} na referência"))
    for f in features:
        value = psi(reference[f], ok[f].astype(float))
        status = "falha" if value > PSI_ALERT else "atencao" if value > PSI_WARN else "ok"
        rows.append(_row("drift", f"psi_{f}", value, PSI_ALERT, status))
    return rows


def performance_checks(metrics: dict, criteria: dict, label_year: int) -> list[dict]:
    """Desempenho do @champion no ano mais recente com rótulo observado (recall separado por trajetória)."""
    spec = [("pr_auc", "min_pr_auc"), ("recall", "min_recall"),
            ("recall_queda", "min_recall_queda"), ("recall_permanece", "min_recall_permanece")]
    rows = []
    for metric, key in spec:
        value = metrics.get(metric, float("nan"))
        if value is None or np.isnan(value):
            rows.append(_row("desempenho", metric, None, criteria[key], "amostra_insuficiente",
                             f"sem casos no ano de origem {label_year}"))
        else:
            rows.append(_row("desempenho", metric, value, criteria[key],
                             "falha" if value < criteria[key] else "ok", f"ano de origem {label_year}"))
    return rows


def failed_checks(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] == "falha"]
