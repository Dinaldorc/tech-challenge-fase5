"""Testes do deploy seguro: ordem endpoint -> smoke test -> aliases, rollback automático e manual."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.deploy import SIMULATED_FAILURE, rollback_target, safe_deploy, smoke_checks  # noqa: E402
from src.jobs import job_definitions  # noqa: E402


def _preds(status):
    return pd.DataFrame({"status": status, "erros": None, "probabilidade": [0.2 if s == "ok" else None for s in status],
                         "sinal_apoio": "sim", "faixa": "media", "limiar": 0.1})


class FakeRegistry:
    """Simula o endpoint e o registro: guarda a ordem das operações."""

    def __init__(self, champion=None, smoke_ok=True, deploy_error_on=None):
        self.served, self.aliases, self.tags, self.events = None, {}, {}, []
        if champion:
            self.served, self.aliases[config.CHAMPION_ALIAS] = champion, champion
        self.smoke_ok, self.deploy_error_on = smoke_ok, deploy_error_on

    def deploy(self, v):
        self.events.append(("deploy", v))
        if v == self.deploy_error_on:
            raise TimeoutError("endpoint não ficou pronto")
        self.served = v

    def smoke(self, v):
        self.events.append(("smoke", v))
        status = ["ok", "ok", "erro"] if self.smoke_ok else ["ok", "erro", "erro"]
        return smoke_checks(_preds(status), 2, [self.served], v)

    def set_alias(self, alias, v):
        self.events.append(("alias", alias, v))
        self.aliases[alias] = v

    def tag(self, v, k, value):
        self.tags.setdefault(v, {})[k] = value

    def run(self, new):
        return safe_deploy(new, self.aliases.get(config.CHAMPION_ALIAS), deploy=self.deploy, smoke=self.smoke,
                           set_alias=self.set_alias, tag=self.tag)


def test_smoke_checks():
    ok = smoke_checks(_preds(["ok", "ok", "erro"]), 2, ["5"], "5")
    assert all(c["ok"] for c in ok)
    names = {c["check"]: c["ok"] for c in smoke_checks(_preds(["ok", "ok", "ok"]), 2, ["4"], "5")}
    assert names == {"versao_servida": False, "contrato_de_saida": True,
                     "entrada_valida_pontuada": True, "entrada_invalida_rejeitada": False}
    sim = smoke_checks(_preds(["ok", "ok", "erro"]), 2, ["5"], "5", simulate_failure=True)
    assert sim[-1] == {"check": "falha_simulada", "ok": False, "detalhe": SIMULATED_FAILURE}
    sem_coluna = smoke_checks(_preds(["ok"]).drop(columns="faixa"), 1, ["5"], "5")
    assert not next(c for c in sem_coluna if c["check"] == "contrato_de_saida")["ok"]


def test_promove_so_depois_do_smoke_test():
    reg = FakeRegistry(champion="4")
    res = reg.run("5")
    assert res.status == "promovido" and res.champion_after == "5"
    assert reg.events == [("deploy", "5"), ("smoke", "5"),
                          ("alias", config.PREVIOUS_ALIAS, "4"), ("alias", config.CHAMPION_ALIAS, "5")]
    assert reg.tags["5"]["deploy_status"] == "promovido"


def test_smoke_reprovado_reverte_endpoint_e_mantem_champion():
    reg = FakeRegistry(champion="4", smoke_ok=False)
    res = reg.run("5")
    assert res.status == "rollback" and res.champion_after == "4"
    assert reg.served == "4" and reg.aliases == {config.CHAMPION_ALIAS: "4"}
    assert reg.events[-1] == ("deploy", "4")
    assert reg.tags["5"]["deploy_status"] == "rollback"
    assert "entrada_valida_pontuada" in reg.tags["5"]["rollback_motivo"]


def test_erro_no_deploy_tambem_reverte():
    reg = FakeRegistry(champion="4", deploy_error_on="5")
    res = reg.run("5")
    assert res.status == "rollback" and "TimeoutError" in res.reason and reg.served == "4"


def test_primeiro_deploy_sem_champion():
    reg = FakeRegistry()
    assert reg.run("1").status == "promovido"
    assert config.PREVIOUS_ALIAS not in reg.aliases and reg.aliases[config.CHAMPION_ALIAS] == "1"


def test_alvo_do_rollback_manual():
    assert rollback_target("5", "4", "") == "4"
    assert rollback_target("5", "4", " 3 ") == "3"
    with pytest.raises(ValueError):
        rollback_target("5", None, "")
    with pytest.raises(ValueError):
        rollback_target("5", "4", "5")


def test_job_de_treino_tem_parametro_simular_falha():
    treino = job_definitions("/Workspace/Users/alguem/repo")["passos_magicos_treino"]
    assert [(p.name, p.default) for p in treino["parameters"]] == [("simular_falha", "nao")]
