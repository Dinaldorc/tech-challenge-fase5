"""Deploy seguro do modelo no endpoint de Model Serving, com smoke test e rollback automático.

Ordem (notebook 03, Job de treino):
  1. a nova versão, aprovada no quality gate, vai para o endpoint;
  2. smoke test no endpoint: versão servida, contrato de saída, entrada válida e inválida;
  3. só se passar: @anterior <- champion atual e @champion <- nova versão;
  4. se falhar: o endpoint volta para o champion atual, a versão recebe tags com o motivo
     e o Job falha (RuntimeError), o que dispara a notificação.

O notebook 05 faz o rollback manual com as mesmas funções. A lógica recebe as operações
externas como funções, para ser testada sem Databricks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd

from src import config

OUTPUT_COLUMNS = ["status", "erros", "probabilidade", "sinal_apoio", "faixa", "limiar"]
SIMULATED_FAILURE = "falha simulada (parâmetro simular_falha=sim)"


def smoke_checks(predictions: pd.DataFrame, n_valid: int, served: list[str], expected_version: str,
                 simulate_failure: bool = False) -> list[dict]:
    """Verificações do smoke test. As n_valid primeiras linhas são válidas e as demais, inválidas."""
    checks = [{"check": "versao_servida", "ok": served == [str(expected_version)],
               "detalhe": f"servidas={served}, esperada={expected_version}"}]
    missing = [c for c in OUTPUT_COLUMNS if c not in predictions.columns]
    checks.append({"check": "contrato_de_saida", "ok": not missing, "detalhe": f"faltando={missing}"})
    if not missing:
        valid, invalid = predictions.iloc[:n_valid], predictions.iloc[n_valid:]
        proba = pd.to_numeric(valid["probabilidade"], errors="coerce")
        checks.append({"check": "entrada_valida_pontuada",
                       "ok": len(valid) > 0 and (valid["status"] == "ok").all() and proba.between(0, 1).all(),
                       "detalhe": f"status={valid['status'].tolist()}"})
        checks.append({"check": "entrada_invalida_rejeitada",
                       "ok": len(invalid) > 0 and (invalid["status"] == "erro").all(),
                       "detalhe": f"status={invalid['status'].tolist()}"})
    if simulate_failure:
        checks.append({"check": "falha_simulada", "ok": False, "detalhe": SIMULATED_FAILURE})
    return checks


def failed(checks: list[dict]) -> list[str]:
    return [c["check"] for c in checks if not c["ok"]]


@dataclass
class DeployResult:
    status: str  # "promovido" | "rollback" | "nao_promovido"
    new_version: str
    champion_before: str | None
    champion_after: str | None
    checks: list[dict] = field(default_factory=list)
    reason: str = ""


def safe_deploy(new_version: str, champion_before: str | None, *,
                deploy: Callable[[str], None],
                smoke: Callable[[str], list[dict]],
                set_alias: Callable[[str, str], None],
                tag: Callable[[str, str, str], None]) -> DeployResult:
    """Deploy da nova versão -> smoke test -> aliases; em falha, volta o endpoint para o champion.

    deploy(version) atualiza o endpoint e espera ficar pronto; smoke(version) devolve as verificações;
    set_alias(alias, version); tag(version, chave, valor).
    """
    new_version = str(new_version)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    checks: list[dict] = []
    try:
        deploy(new_version)
        checks = smoke(new_version)
        reason = ", ".join(failed(checks))
    except Exception as e:  # falha no próprio deploy também aciona o rollback
        reason = f"erro no deploy: {type(e).__name__}: {e}"[:500]

    if not reason:
        if champion_before and champion_before != new_version:
            set_alias(config.PREVIOUS_ALIAS, champion_before)
        set_alias(config.CHAMPION_ALIAS, new_version)
        tag(new_version, "deploy_status", "promovido")
        tag(new_version, "deploy_em", now)
        return DeployResult("promovido", new_version, champion_before, new_version, checks)

    tag(new_version, "deploy_status", "rollback")
    tag(new_version, "rollback_motivo", reason[:250])
    tag(new_version, "rollback_em", now)
    if champion_before:
        deploy(champion_before)  # se isto falhar, a exceção sobe: o endpoint precisa de atenção manual
    return DeployResult("rollback", new_version, champion_before, champion_before, checks, reason)


def rollback_target(champion: str | None, previous: str | None, requested: str | None) -> str:
    """Versão alvo do rollback manual: a pedida ou, por padrão, @anterior."""
    target = (requested or "").strip() or previous
    if not target:
        raise ValueError("Sem versão alvo: informe 'versao' ou garanta que o alias @anterior existe.")
    if str(target) == str(champion):
        raise ValueError(f"A versão {target} já é o @champion.")
    return str(target)


# ---------- integração com a Databricks (usada pelos notebooks 03 e 05) ----------

def served_versions(w, endpoint: str) -> list[str]:
    ep = w.serving_endpoints.get(endpoint)
    entities = (ep.config.served_entities if ep.config else None) or []
    return sorted(str(e.entity_version) for e in entities)


def deploy_version(w, endpoint: str, model_name: str, version: str, minutes: int = 40) -> None:
    """Cria ou atualiza o endpoint para servir só esta versão e espera ficar pronto."""
    from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

    served = ServedEntityInput(entity_name=model_name, entity_version=str(version),
                               workload_size="Small", scale_to_zero_enabled=True)
    if endpoint in [e.name for e in w.serving_endpoints.list()]:
        w.serving_endpoints.update_config_and_wait(name=endpoint, served_entities=[served],
                                                   timeout=timedelta(minutes=minutes))
    else:  # a criação do endpoint costuma levar de 10 a 20 minutos
        w.serving_endpoints.create_and_wait(
            name=endpoint, config=EndpointCoreConfigInput(name=endpoint, served_entities=[served]),
            timeout=timedelta(minutes=minutes))


def enable_inference_table(w, endpoint: str, catalog: str, schema: str, prefix: str) -> str:
    """Liga a tabela de inferência do AI Gateway (grava toda chamada ao endpoint, inclusive externas).

    Devolve uma mensagem; não levanta exceção, porque o recurso pode não existir no workspace
    (ex.: limitações da Free Edition). Nesse caso o monitoramento usa só o inference_log.
    """
    from databricks.sdk.service.serving import AiGatewayInferenceTableConfig

    try:
        current = w.serving_endpoints.get(endpoint).ai_gateway
        cfg = current.inference_table_config if current else None
        if cfg and cfg.enabled:
            return f"tabela de inferência já ativa: {cfg.catalog_name}.{cfg.schema_name}.{cfg.table_name_prefix}_payload"
        w.serving_endpoints.put_ai_gateway(
            name=endpoint,
            inference_table_config=AiGatewayInferenceTableConfig(
                catalog_name=catalog, schema_name=schema, table_name_prefix=prefix, enabled=True),
            # mantém o que já estiver configurado no gateway
            guardrails=current.guardrails if current else None,
            rate_limits=current.rate_limits if current else None,
            usage_tracking_config=current.usage_tracking_config if current else None,
        )
        return f"tabela de inferência ativada: {catalog}.{schema}.{prefix}_payload"
    except Exception as e:
        return f"tabela de inferência indisponível neste workspace ({type(e).__name__}: {str(e)[:200]})"


def query_endpoint(w, endpoint: str, payload: pd.DataFrame, request_id: str | None = None) -> pd.DataFrame:
    import json

    resp = w.serving_endpoints.query(name=endpoint, client_request_id=request_id,
                                     dataframe_records=json.loads(payload.to_json(orient="records")))
    return pd.DataFrame(resp.predictions)


def endpoint_smoke(w, endpoint: str, valid: pd.DataFrame, invalid: pd.DataFrame,
                   simulate_failure: bool = False) -> Callable[[str], list[dict]]:
    """Função de smoke test para safe_deploy: consulta o endpoint com entradas válidas e inválidas."""
    def run(version: str) -> list[dict]:
        payload = pd.concat([valid, invalid], ignore_index=True)
        preds = query_endpoint(w, endpoint, payload, request_id="smoke_test")
        return smoke_checks(preds, len(valid), served_versions(w, endpoint), version, simulate_failure)
    return run
