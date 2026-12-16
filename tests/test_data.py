"""Testes da padronização da base PEDE com dados sintéticos (nenhum dado real no repositório)."""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import (  # noqa: E402
    build_bronze,
    build_silver,
    column_year,
    normalize_pedra,
    parse_fase,
    parse_idade,
)
from src.features import build_next_year_dataset  # noqa: E402


def test_parse_fase_formatos_de_cada_ano():
    s = pd.Series(["ALFA", "FASE 3", "3B", 7, "10A"])
    assert parse_fase(s).tolist() == [0, 3, 3, 7, 10]


def test_parse_idade_gravada_como_data():
    s = pd.Series([12, datetime(1900, 1, 11), "9"], dtype=object)
    assert parse_idade(s).tolist() == [12, 11, 9]


def test_column_year():
    assert column_year("INDE 22") == 2022
    assert column_year("Pedra 2023") == 2023
    assert column_year("IAA") is None


def test_normalize_pedra():
    s = pd.Series(["Ágata", "Agata", "Quartzo", "INCLUIR", None])
    out = normalize_pedra(s)
    assert out.tolist()[:3] == ["agata", "agata", "quartzo"]
    assert out.iloc[3:].isna().all()


def _sheet(year, ras, nasc, fases, fases_ideais, pedras, indes, idades, genero="Feminino", ingresso=2020):
    n = len(ras)
    return pd.DataFrame(
        {
            "RA": ras,
            "Fase": fases,
            f"INDE {year}": indes,
            f"Pedra {year}": pedras,
            "INDE 22": [9.9] * n,  # histórico de outro ano: não pode ser lido como INDE do ano
            "Nome Anonimizado": [f"Aluno-{i}" for i in range(n)],
            "Data de Nasc": nasc,
            "Idade": idades,
            "Gênero": [genero] * n,
            "Ano ingresso": [ingresso] * n,
            "Fase Ideal": fases_ideais,
            "Defasagem": [0] * n,
            "IAA": [10.002] * n,
        }
    )


def _sheets():
    s2024 = _sheet(
        2024, ["RA-10", "RA-11"], [pd.Timestamp("2014-03-01"), pd.Timestamp("2013-05-02")],
        ["2A", "3B"], ["Fase 2 (5° e 6° ano)", "Fase 3 (7° e 8° ano)"], ["Quartzo", "Ágata"],
        [5.5, 7.0], [10, 11],
    )
    # 2025: RA renumerado (RA-1, RA-2) e nova escala de fases
    s2025 = _sheet(
        2025, ["RA-1", "RA-2"], [pd.Timestamp("2014-03-01"), pd.Timestamp("2010-01-01")],
        ["4A", "11A"], ["Fase 4 (6° ano)", "Fase 11 (Casa Mágica)"], ["Quartzo", "Quartzo"],
        [5.0, 5.0], [11, 15],
    )
    return {"PEDE2024": s2024, "PEDE2025": s2025}


def test_bronze_nomes_validos_para_delta():
    sheets = {
        "PEDE2022": pd.DataFrame({"Fase ideal": ["Fase 1"], "Ano ingresso": [2020], "Nº Av": [2]}),
        "PEDE2023": pd.DataFrame({"Fase Ideal": ["Fase 2"], "Destaque IPV": ["x"], "Destaque IPV.1": ["y"]}),
    }
    bronze = build_bronze(sheets)
    lower = [c.lower() for c in bronze.columns]
    assert len(set(lower)) == len(lower)  # Delta não diferencia maiúsculas
    assert all(c.replace("_", "").isalnum() for c in bronze.columns)
    assert bronze["fase_ideal"].tolist() == ["Fase 1", "Fase 2"]
    # valores em texto; ausências como None (null no Spark), nunca NaN ou "nan"
    assert bronze["ano_ingresso"].iloc[0] == "2020" and bronze["ano_ingresso"].iloc[1] is None


def test_vinculo_ano_com_ra_renumerado():
    silver = build_silver(_sheets())
    ids = silver.set_index(config.YEAR_COL)[config.ID_COL]
    # RA-10 (2024) e RA-1 (2025) são o mesmo aluno: mesma data de nascimento, gênero, ingresso, idade +1
    a2024 = silver[(silver.ano == 2024) & (silver.idade == 10)][config.ID_COL].item()
    a2025 = silver[(silver.ano == 2025) & (silver.idade == 11)][config.ID_COL].item()
    assert a2024 == a2025
    # RA-2 de 2025 não tem correspondente: não pode herdar o id de ninguém de 2024
    assert ids.nunique() == 3
    assert silver.attrs["linkage"][0]["vinculados"] == 1


def test_silver_sem_identificadores_e_com_correcoes():
    silver = build_silver(_sheets())
    assert not {"nome", "ra", "data_nasc"} & set(silver.columns)
    assert (silver["inde"] < 9.9).all()  # usou o INDE do próprio ano, não o histórico
    assert silver["iaa"].max() == 10.0  # 10.002 é arredondamento -> 10
    assert set(silver["anos_pm"]) == {4, 5}


def test_harmonizacao_de_fase_2025():
    silver = build_silver(_sheets())
    s25 = silver[silver.ano == 2025].set_index("idade")
    # Fase 4 nova (6º ano) -> Fase 2 antiga (5º e 6º ano); fase ideal idem -> defasagem 0
    assert s25.loc[11, "fase"] == 2 and s25.loc[11, "defasagem"] == 0
    assert s25.loc[11, "fase_original"] == 4
    # Casa Mágica não tem equivalente
    assert bool(s25.loc[15, "casa_magica"]) and pd.isna(s25.loc[15, "defasagem"])


def test_alvo_quartzo_ano_seguinte():
    silver = build_silver(_sheets())
    gold = build_next_year_dataset(silver, "quartzo_next_year")
    assert len(gold) == 1  # só o aluno vinculado forma par 2024 -> 2025
    row = gold.iloc[0]
    assert row[config.YEAR_COL] == 2024 and row["inde"] == 5.5 and row[config.TARGET_COL] == 1


def test_casa_magica_fora_do_alvo():
    silver = pd.DataFrame(
        {
            config.ID_COL: ["a", "a"],
            config.YEAR_COL: [2024, 2025],
            "inde": [6.5, 5.0],
            "pedra": ["agata", "quartzo"],
            "casa_magica": [False, True],
        }
    )
    assert build_next_year_dataset(silver, "quartzo_next_year").empty


def test_tendencia_usa_so_o_ano_anterior():
    from src.features import add_trend_features

    silver = pd.DataFrame(
        {
            config.ID_COL: ["a", "a", "a", "b"],
            config.YEAR_COL: [2022, 2023, 2024, 2023],
            "inde": [6.0, 7.0, 6.5, 8.0],
        }
    )
    out = add_trend_features(silver).set_index([config.ID_COL, config.YEAR_COL])
    assert pd.isna(out.loc[("a", 2022), "inde_delta"])  # sem ano anterior
    assert out.loc[("a", 2023), "inde_delta"] == 1.0
    assert out.loc[("a", 2024), "inde_delta"] == -0.5  # nunca usa o ano seguinte
    assert pd.isna(out.loc[("b", 2023), "inde_delta"])
