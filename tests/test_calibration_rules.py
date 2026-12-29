"""Testes da calibração de Platt, das faixas de saída, do gênero e da comparação com regras de INDE."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import normalize_genero  # noqa: E402
from src.features import make_preprocessor  # noqa: E402
from src.predict import RiscoAcompanhamentoModel, risk_band  # noqa: E402
from src.train import (  # noqa: E402
    PlattCalibrator,
    calibration_table,
    inde_rule_comparison,
    learned_inde_cut,
)

RNG = np.random.default_rng(42)


def _inflated(n=2000):
    """Probabilidades infladas (como as de class_weight='balanced') para uma classe rara."""
    y = (RNG.uniform(size=n) < 0.12).astype(int)
    z = RNG.normal(0, 1, n) + 1.6 * y
    p_raw = 1 / (1 + np.exp(-(z + 0.8)))  # deslocada para cima
    return p_raw, y


def test_platt_corrige_probabilidade_inflada_sem_mudar_a_ordem():
    p_raw, y = _inflated()
    cal = PlattCalibrator().fit(p_raw, y)
    p = cal.transform(p_raw)
    assert abs(p.mean() - y.mean()) < 0.02 < abs(p_raw.mean() - y.mean())
    order_raw, order_cal = np.argsort(p_raw, kind="stable"), np.argsort(p, kind="stable")
    assert (np.diff(p[order_raw]) >= -1e-12).all()  # crescente na ordem original
    brier = lambda q: np.mean((q - y) ** 2)
    assert brier(p) < brier(p_raw)
    assert len(order_cal) == len(order_raw)


def test_platt_com_entrada_constante_devolve_prevalencia():
    y = np.array([0, 0, 0, 1] * 25)
    cal = PlattCalibrator().fit(np.full(100, 0.3), y)
    assert np.allclose(cal.transform([0.1, 0.9]), 0.25)


def test_tabela_de_calibracao():
    p_raw, y = _inflated(1000)
    tab = calibration_table(y, p_raw, n_bins=5)
    assert len(tab) == 5 and tab["n"].sum() == 1000
    assert (tab["prevista"].diff().dropna() > 0).all()


def test_faixas_relativas_ao_limiar():
    thr = 0.108
    assert risk_band(0.05, thr) == "baixa"
    assert risk_band(0.12, thr) == "media"
    assert risk_band(0.35, thr) == "alta"
    assert risk_band(0.4, 0.5) == "baixa"  # limiar acima da faixa alta: abaixo dele nunca é alta
    assert risk_band(0.6, 0.5) == "alta"


def test_wrapper_aplica_calibrador_e_limiar_na_mesma_escala():
    X = pd.DataFrame({"inde": np.linspace(3, 10, 400)})
    y = (X["inde"] < 6.2).astype(int)
    pipe = Pipeline([("prep", make_preprocessor(["inde"])),
                     ("clf", LogisticRegression(class_weight="balanced"))]).fit(X, y)
    cal = PlattCalibrator().fit(pipe.predict_proba(X)[:, 1], y)
    w = RiscoAcompanhamentoModel(pipe, ["inde"], threshold=0.2, calibrator=cal)
    out = w.predict(None, pd.DataFrame({"inde": [4.0, 9.5, 42.0]}))
    assert out["probabilidade"].iloc[0] > 0.2 and out["sinal_apoio"].iloc[0] == "sim"
    assert out["probabilidade"].iloc[1] < 0.2 and out["faixa"].iloc[1] == "baixa"
    assert out["status"].iloc[2] == "erro"
    # modelo antigo, sem calibrador (atributo ausente), continua funcionando
    old = RiscoAcompanhamentoModel(pipe, ["inde"], threshold=0.5)
    del old.calibrator
    assert old.predict(None, pd.DataFrame({"inde": [4.0]}))["status"].iloc[0] == "ok"


def test_normaliza_genero_entre_anos():
    s = pd.Series(["Menina", "Menino", "Feminino", " masculino ", "outro", None])
    out = normalize_genero(s)
    assert out.iloc[:4].tolist() == ["Feminino", "Masculino", "Feminino", "Masculino"]
    assert out.iloc[4:].isna().all()


def test_corte_aprendido_e_regras_de_inde():
    feats = ["inde", "ieg"]
    X = pd.DataFrame({"inde": np.linspace(3, 10, 500), "ieg": np.nan})
    y = (X["inde"] < 6.5).astype(int)
    pipe = Pipeline([("prep", make_preprocessor(["inde"])), ("clf", LogisticRegression())]).fit(X[feats], y)
    cut = learned_inde_cut(pipe, None, 0.5, feats)
    assert 6.0 < cut < 7.0
    multi = Pipeline([("prep", make_preprocessor(feats)), ("clf", LogisticRegression())])
    multi.fit(X.assign(ieg=RNG.normal(size=500))[feats], y)
    assert learned_inde_cut(multi, None, 0.5, feats) is None  # mais de uma feature: sem corte único

    df = pd.DataFrame({"inde": [5.5, 6.2, 6.8, 7.5, 8.0],
                       "pedra": ["quartzo", "agata", "agata", "ametista", "topazio"]})
    yt = [1, 1, 1, 0, 0]
    rules = inde_rule_comparison(df, yt, [6.0, 7.0], learned_cut=6.5).set_index("regra")
    assert rules.loc["INDE < 6", "quedas_antecipadas"] == "0/2"
    assert rules.loc["INDE < 7", "recall"] == 1.0 and rules.loc["INDE < 7", "quedas_antecipadas"] == "2/2"
    assert any(r.startswith("modelo (corte aprendido") for r in rules.index)
    assert list(rules["sinalizados"]) == sorted(rules["sinalizados"])  # ordenado pelo corte
    assert config.FAIXA_ALTA > 0
