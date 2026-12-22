"""Construção do alvo, das features e da divisão temporal.

Regra anti-vazamento: features vêm SEMPRE do ano t; o alvo vem do ano t+1.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def _target_defasagem(nxt: pd.DataFrame) -> pd.Series:
    # Defasagem negativa = estudante abaixo da fase ideal para a idade/escolaridade
    return (nxt["defasagem"] < 0).astype("Int64").where(nxt["defasagem"].notna())


def _target_not_pv(nxt: pd.DataFrame) -> pd.Series:
    return (1 - nxt["atingiu_pv"]).astype("Int64").where(nxt["atingiu_pv"].notna())


def _target_inde_drop(nxt: pd.DataFrame, cur_inde: pd.Series) -> pd.Series:
    return (nxt["inde"] < cur_inde).astype("Int64").where(nxt["inde"].notna() & cur_inde.notna())


def _target_quartzo(nxt: pd.DataFrame) -> pd.Series:
    # Casa Mágica tem INDE calculado com outra fórmula (sem IAN, com ITP/OE): fora do alvo
    valid = nxt["pedra"].notna()
    if "casa_magica" in nxt.columns:
        valid &= ~nxt["casa_magica"].fillna(False).astype(bool)
    return (nxt["pedra"] == "quartzo").astype("Int64").where(valid)


def pair_next_year(silver: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Junta (estudante, t), já com as features de tendência, a (estudante, t+1).

    Retorna o par (merged, nxt_view): merged tem as colunas do ano t com o nome original e as do
    ano t+1 com sufixo "_next"; nxt_view traz só as colunas de t+1, sem o sufixo, alinhadas a merged.
    """
    cur = add_trend_features(silver)
    nxt = silver.copy()
    nxt[config.YEAR_COL] = nxt[config.YEAR_COL] - 1  # alinha t+1 com t
    merged = cur.merge(nxt, on=[config.ID_COL, config.YEAR_COL], suffixes=("", "_next"), how="inner")
    nxt_view = merged[[c for c in merged.columns if c.endswith("_next")]]
    nxt_view.columns = [c[: -len("_next")] for c in nxt_view.columns]
    return merged, nxt_view


TARGET_STRATEGIES = ("quartzo_next_year", "defasagem_next_year", "not_pv_next_year", "inde_drop_next_year")


def build_next_year_dataset(silver: pd.DataFrame, strategy: str = config.TARGET_STRATEGY) -> pd.DataFrame:
    """Junta (estudante, t) com (estudante, t+1) e cria o alvo observado em t+1.

    Estudantes sem registro em t+1 ficam fora (não há rótulo observável).
    Essa perda deve ser quantificada no notebook 01 (possível viés de evasão).
    """
    if strategy not in TARGET_STRATEGIES:
        raise ValueError(f"strategy deve ser uma de {TARGET_STRATEGIES}")

    merged, nxt_view = pair_next_year(silver)

    if strategy == "quartzo_next_year":
        merged[config.TARGET_COL] = _target_quartzo(nxt_view)
    elif strategy == "defasagem_next_year":
        merged[config.TARGET_COL] = _target_defasagem(nxt_view)
    elif strategy == "not_pv_next_year":
        merged[config.TARGET_COL] = _target_not_pv(nxt_view)
    else:
        merged[config.TARGET_COL] = _target_inde_drop(nxt_view, merged["inde"])

    # pedra do ano t: só para a análise de trajetória (permanece x cai para Quartzo), nunca feature
    aux = [c for c in config.AUX_COLS if c in merged.columns]
    keep = [config.ID_COL, config.YEAR_COL] + feature_columns(merged) + aux + [config.TARGET_COL]
    out = merged[keep].dropna(subset=[config.TARGET_COL]).reset_index(drop=True)
    out[config.TARGET_COL] = out[config.TARGET_COL].astype(int)
    for c in aux:  # texto com None (null no Spark), nunca NaN misturado com str
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out


def add_trend_features(silver: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta <col>_delta = valor em t - valor em t-1 (mesmo estudante).

    Usa só o passado do próprio estudante, logo está disponível no momento da previsão.
    """
    cols = [c for c in config.TREND_SOURCE_COLS if c in silver.columns]
    prev = silver[[config.ID_COL, config.YEAR_COL] + cols].copy()
    prev[config.YEAR_COL] = prev[config.YEAR_COL] + 1  # o ano t-1 alinhado ao ano t
    out = silver.merge(prev, on=[config.ID_COL, config.YEAR_COL], how="left", suffixes=("", "_prev"))
    for c in cols:
        out[f"{c}_delta"] = out[c] - out[f"{c}_prev"]
    return out.drop(columns=[f"{c}_prev" for c in cols])


def feature_columns(df: pd.DataFrame, include_trend: bool = True) -> list[str]:
    cols = config.NUMERIC_FEATURES + (config.TREND_FEATURES if include_trend else [])
    return [c for c in cols if c in df.columns and c not in config.EXCLUDED_FROM_FEATURES]


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    """Imputação e escala ajustadas apenas no treino (dentro do Pipeline)."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer([("num", numeric, features)], remainder="drop")


def temporal_split(df: pd.DataFrame, test_year: int | None = None):
    """Treino = pares com origem antes de test_year; teste = origem em test_year.

    Por padrão, o último ano de origem disponível vira teste (simula uso real:
    treinar com o passado e prever o próximo ciclo).
    """
    years = sorted(df[config.YEAR_COL].unique())
    if len(years) < 2:
        raise ValueError("São necessários ao menos 2 anos de origem para a divisão temporal.")
    test_year = test_year or years[-1]
    train = df[df[config.YEAR_COL] < test_year].reset_index(drop=True)
    test = df[df[config.YEAR_COL] == test_year].reset_index(drop=True)
    return train, test
