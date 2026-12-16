import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import normalize_column_name, quality_report  # noqa: E402
from src.features import build_next_year_dataset, make_preprocessor, temporal_split  # noqa: E402
from src.predict import InputValidationError, RiscoAcompanhamentoModel, validate_record  # noqa: E402
from src.train import quality_gate  # noqa: E402

FEATURES = ["inde", "ieg", "fase"]


def _valid():
    return {"inde": 7.2, "ieg": 8.0, "fase": 3}


def test_registro_valido():
    assert validate_record(_valid(), FEATURES) == []


def test_nulos_sao_aceitos():
    assert validate_record({"inde": None, "ieg": 8.0, "fase": 3}, FEATURES) == []


def test_fora_da_faixa():
    errs = validate_record({**_valid(), "inde": 15.0}, FEATURES)
    assert any("fora da faixa" in e for e in errs)


def test_tipo_invalido():
    errs = validate_record({**_valid(), "ieg": "alto"}, FEATURES)
    assert any("não numérico" in e for e in errs)


def test_campo_inesperado():
    errs = validate_record({**_valid(), "nome": "Fulano"}, FEATURES)
    assert any("não esperados" in e for e in errs)


def test_todos_nulos():
    errs = validate_record({f: None for f in FEATURES}, FEATURES)
    assert "nenhuma feature informada" in errs


def _model():
    X = pd.DataFrame({"inde": [5, 6, 7, 8], "ieg": [5, 6, 7, 8], "fase": [1, 2, 3, 4]})
    y = [0, 1, 0, 1]
    pipe = Pipeline([("prep", make_preprocessor(FEATURES)), ("clf", DummyClassifier(strategy="prior"))]).fit(X, y)
    return RiscoAcompanhamentoModel(pipe, FEATURES, threshold=0.5)


def test_modelo_retorna_erro_por_linha_sem_quebrar():
    df = pd.DataFrame([_valid(), {**_valid(), "inde": 99.0}])
    out = _model().predict(None, df)
    assert list(out["status"]) == ["ok", "erro"]
    assert not math.isnan(out.loc[0, "probabilidade"])
    assert math.isnan(out.loc[1, "probabilidade"])
    assert out["aviso"].str.contains("Não é diagnóstico").all()


def test_entrada_vazia():
    with pytest.raises(InputValidationError):
        _model().predict(None, pd.DataFrame(columns=FEATURES))


def test_normalize_column_name():
    assert normalize_column_name("INDE 2023") == "inde"
    assert normalize_column_name("Instituição de ensino") == "instituicao_de_ensino"
    assert normalize_column_name("Defas") == "defas"


def test_alvo_vem_do_ano_seguinte_sem_vazamento():
    silver = pd.DataFrame(
        {
            config.ID_COL: ["a", "a", "b", "b"],
            config.YEAR_COL: [2022, 2023, 2022, 2023],
            "inde": [6.0, 7.0, 8.0, 5.0],
            "defasagem": [0, -1, 0, 0],
        }
    )
    ds = build_next_year_dataset(silver, "defasagem_next_year")
    assert set(ds[config.YEAR_COL]) == {2022}
    # features são do ano t (2022), alvo é a defasagem de 2023
    row_a = ds[ds[config.ID_COL] == "a"].iloc[0]
    assert row_a["inde"] == 6.0 and row_a["defasagem"] == 0 and row_a[config.TARGET_COL] == 1
    train, test = temporal_split(pd.concat([ds, ds.assign(**{config.YEAR_COL: 2023})]))
    assert train[config.YEAR_COL].max() < test[config.YEAR_COL].min()


def test_quality_report_detecta_fora_da_faixa():
    rep = quality_report(pd.DataFrame({"inde": [5.0, 11.0, np.nan]})).set_index("coluna")
    assert rep.loc["inde", "fora_da_faixa"] == 1
    assert rep.loc["inde", "pct_nulos"] == pytest.approx(33.33, 0.01)


def test_quality_gate():
    base = {"pr_auc": 0.40, "recall": 0.7, "precision": 0.3, "brier": 0.2}
    good = {"pr_auc": 0.50, "recall": 0.7, "precision": 0.4, "brier": 0.18}
    bad = {**good, "pr_auc": 0.41}
    assert quality_gate(good, base)[0]
    assert not quality_gate(bad, base)[0]


def _m(pr_auc, recall=0.7, precision=0.4, brier=0.15):
    return {"pr_auc": pr_auc, "recall": recall, "precision": precision, "brier": brier}


def test_promocao_candidato_aprovado():
    from src.train import promotion_decision

    tm = {"baseline_prior": _m(0.13), "baseline_inde": _m(0.50), "baseline_defasagem": _m(0.20),
          "cand_x": _m(0.60)}
    d = promotion_decision(tm, "cand_x")
    assert d["promoted"] == "cand_x" and d["candidate_passed"]


def test_promocao_fallback_para_modelo_mais_simples():
    from src.train import promotion_decision

    tm = {"baseline_prior": _m(0.13), "baseline_inde": _m(0.55), "baseline_defasagem": _m(0.20),
          "cand_x": _m(0.556)}
    d = promotion_decision(tm, "cand_x")
    assert not d["candidate_passed"]
    assert d["promoted"] == "baseline_inde" and "fallback" in d["rule"]


def test_promocao_nada_quando_ninguem_cumpre():
    from src.train import promotion_decision

    ruim = dict(recall=0.3)
    tm = {"baseline_prior": _m(0.13), "baseline_inde": _m(0.55, **ruim),
          "baseline_defasagem": _m(0.20, **ruim), "cand_x": _m(0.556, **ruim)}
    assert promotion_decision(tm, "cand_x")["promoted"] is None


def test_features_conhecidas_nao_usadas_sao_ignoradas():
    # modelo que só usa INDE recebe o registro completo da aplicação
    assert validate_record({"inde": 6.5, "ieg": 8.0, "defasagem": -1}, ["inde"]) == []
    # mas campos fora do esquema continuam recusados
    assert any("não esperados" in e for e in validate_record({"inde": 6.5, "ra": "RA-1"}, ["inde"]))
