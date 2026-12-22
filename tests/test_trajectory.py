"""Testes das métricas por trajetória (permanece x cai para Quartzo), bootstrap e resumo operacional."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import train as T  # noqa: E402
from src.features import build_next_year_dataset, feature_columns  # noqa: E402

#            permanece  permanece  cai(agata)  cai(ametista)  sai       fora     fora      desconhecida
PEDRA_T = ["quartzo", "quartzo", "agata", "ametista", "quartzo", "agata", "topazio", None]
Y = [1, 1, 1, 1, 0, 0, 0, 0]
PROBA = [0.9, 0.8, 0.7, 0.2, 0.6, 0.65, 0.1, 0.1]
THR = 0.5


def test_rotulos_de_trajetoria():
    assert T.trajectory_labels(PEDRA_T, Y).tolist() == [
        "permanece_quartzo", "permanece_quartzo", "cai_para_quartzo", "cai_para_quartzo",
        "sai_do_quartzo", "fora_do_quartzo", "fora_do_quartzo", "pedra_t_desconhecida",
    ]


def test_metricas_separam_permanencia_e_queda():
    m = T.trajectory_metrics(PEDRA_T, Y, PROBA, THR)
    assert m["recall_permanece"] == 1.0
    assert m["recall_queda"] == 0.5  # pegou a queda da Ágata, perdeu a da Ametista
    # fora do Quartzo hoje e sinalizados: queda da Ágata (acerto) e Ágata que fica (alarme)
    assert m["precisao_queda"] == 0.5
    assert m["alarme_fora_do_quartzo"] == 0.5


def test_relatorio_detalha_origem_da_queda():
    rep = T.trajectory_report(PEDRA_T, Y, PROBA, THR).set_index(["trajetoria", "origem"])
    assert rep.loc[("cai_para_quartzo", "todas"), "n"] == 2
    assert rep.loc[("cai_para_quartzo", "agata"), "taxa_sinalizados"] == 1.0
    assert rep.loc[("cai_para_quartzo", "ametista"), "taxa_sinalizados"] == 0.0
    assert ("cai_para_quartzo", "topazio") not in rep.index  # origem sem casos não aparece


def test_resumo_operacional():
    ops = T.operational_summary(PEDRA_T, Y, PROBA, THR)
    assert ops["estudantes_sinalizados"] == 5 and ops["quartzo_em_t1"] == 4
    assert ops["acertos_por_100_sinalizados"] == 60.0
    assert ops["caem_para_quartzo"] == 2 and ops["quedas_sinalizadas"] == 1 and ops["quedas_nao_sinalizadas"] == 1


def test_bootstrap_intervalo_contem_valor_pontual():
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 2, n)
    proba = np.clip(y * 0.4 + rng.uniform(0, 0.6, n), 0, 1)
    pedra = np.where(rng.uniform(size=n) < 0.3, "quartzo", "agata")
    ci = T.bootstrap_metrics(y, proba, 0.5, pedra, n_boot=200).set_index("metrica")
    assert (ci["ic_inf"] <= ci["valor"]).all() and (ci["valor"] <= ci["ic_sup"]).all()
    d = T.bootstrap_difference(y, proba, rng.uniform(size=n), n_boot=200)
    assert d["diferenca_pr_auc"] > 0 and d["ic_inf"] > 0 and d["prob_a_melhor"] > 0.95


def test_pedra_vai_para_gold_mas_nao_vira_feature():
    silver = pd.DataFrame(
        {
            config.ID_COL: ["a", "a"],
            config.YEAR_COL: [2023, 2024],
            "inde": [6.5, 5.0],
            "pedra": ["agata", "quartzo"],
        }
    )
    gold = build_next_year_dataset(silver)
    assert gold.loc[0, "pedra"] == "agata"  # pedra do ano t, não de t+1
    assert "pedra" not in feature_columns(gold)
