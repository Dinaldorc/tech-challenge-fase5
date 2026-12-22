"""Testes da análise complementar de pedra em t+1 (dados sintéticos)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import multiclass as mc  # noqa: E402


def _silver():
    return pd.DataFrame(
        {
            config.ID_COL: ["a", "a", "a", "b", "b", "c", "c"],
            config.YEAR_COL: [2022, 2023, 2024, 2023, 2024, 2023, 2024],
            "inde": [5.5, 6.5, 8.5, 7.0, 5.0, 8.0, 5.0],
            "pedra": ["quartzo", "agata", "topazio", "ametista", "quartzo", "topazio", "quartzo"],
            "casa_magica": [False, False, False, False, False, False, True],
        }
    )


def test_alvo_pedra_vem_do_ano_seguinte():
    df = mc.build_pedra_dataset(_silver()).set_index([config.ID_COL, config.YEAR_COL])
    # a: quartzo(2022) -> agata(2023) -> topazio(2024); b: ametista -> quartzo
    assert df.loc[("a", 2022), mc.PEDRA_TARGET_COL] == 1
    assert df.loc[("a", 2022), mc.CURRENT_PEDRA_COL] == 0
    assert df.loc[("a", 2023), mc.PEDRA_TARGET_COL] == 3
    assert df.loc[("b", 2023), mc.PEDRA_TARGET_COL] == 0
    assert df.loc[("a", 2022), "inde"] == 5.5  # feature do ano t, nunca de t+1
    # último ano sem t+1 e Casa Mágica em t+1 ficam de fora
    assert ("a", 2024) not in df.index and ("c", 2023) not in df.index
    assert len(df) == 3


def test_matriz_de_transicao():
    ct = mc.transition_matrix(mc.build_pedra_dataset(_silver()))
    assert list(ct.index) == list(ct.columns) == ["quartzo", "agata", "ametista", "topazio"]
    assert ct.loc["quartzo", "agata"] == 1 and ct.loc["ametista", "quartzo"] == 1
    assert ct.to_numpy().sum() == 3


def test_baseline_repete_a_pedra_atual():
    X = pd.DataFrame({mc.CURRENT_PEDRA_COL: pd.array([0, 2, None], dtype="Int64")})
    m = mc.RepeatCurrentPedra().fit(X, [1, 1, 3])
    assert m.predict(X).tolist() == [0, 2, 1]  # sem pedra em t -> classe mais frequente
    assert np.allclose(m.predict_proba(X).sum(axis=1), 1.0)


def test_ordinal_respeita_ordem_e_soma_um():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    y = np.digitize(x, [2.5, 5.0, 7.5])  # 4 classes ordenadas pela feature
    X = pd.DataFrame({"x": x})
    m = mc.OrdinalClassifier().fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (400, 4)
    assert np.allclose(proba.sum(axis=1), 1.0) and (proba >= 0).all()
    assert (m.predict(X) == y).mean() > 0.9


def test_metricas_multiclasse():
    y = np.array([0, 1, 2, 3])
    perfeito = mc.evaluate(y, y, y_current=[0, 0, 2, 2])
    assert perfeito["qwk"] == 1.0 and perfeito["mae_faixas"] == 0.0
    assert perfeito["acerto_quem_muda"] == 1.0 and perfeito["pct_muda"] == 0.5
    repete = mc.evaluate(y, np.array([0, 0, 2, 2]), y_current=[0, 0, 2, 2])
    assert repete["acerto_quem_muda"] == 0.0 and repete["recall_quartzo"] == 1.0
    # errar 3 faixas pesa mais que errar 1 no kappa quadrático
    perto = mc.evaluate(y, np.array([1, 1, 2, 3]))["qwk"]
    longe = mc.evaluate(y, np.array([3, 1, 2, 3]))["qwk"]
    assert perto > longe
