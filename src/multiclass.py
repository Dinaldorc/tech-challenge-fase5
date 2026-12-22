"""Análise complementar: em qual pedra o estudante estará no ano t+1 (multiclasse ordinal).

Não substitui o alvo oficial (Pedra Quartzo em t+1, binário): este modelo não passa pelo quality
gate, não é registrado nem servido. Serve para descrever as transições entre pedras e medir quanto
dá para prever além da regra "o estudante repete a pedra atual".

Classes em ordem: quartzo (0) < agata (1) < ametista (2) < topazio (3). Como errar uma faixa é
menos grave que errar três, a métrica principal é o kappa com peso quadrático (QWK).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src import config
from src.data import PEDRAS
from src.features import feature_columns, make_preprocessor, pair_next_year

PEDRA_TARGET_COL = "pedra_next"  # classe da pedra em t+1 (0..3)
CURRENT_PEDRA_COL = "pedra_atual"  # classe da pedra em t (só para o baseline "repete")
CLASSES = list(range(len(PEDRAS)))
PRIMARY_METRIC = "qwk"


def pedra_to_class(series: pd.Series) -> pd.Series:
    return series.map({p: i for i, p in enumerate(PEDRAS)}).astype("Int64")


def build_pedra_dataset(silver: pd.DataFrame) -> pd.DataFrame:
    """Mesmos pares t -> t+1 e mesmas features do alvo oficial; alvo = pedra em t+1.

    Como no alvo oficial, a Casa Mágica em t+1 fica de fora (INDE com outra fórmula).
    """
    merged, nxt = pair_next_year(silver)
    valid = nxt["pedra"].notna()
    if "casa_magica" in nxt.columns:
        valid &= ~nxt["casa_magica"].fillna(False).astype(bool)
    merged[PEDRA_TARGET_COL] = pedra_to_class(nxt["pedra"]).where(valid)
    merged[CURRENT_PEDRA_COL] = pedra_to_class(merged["pedra"])

    keep = [config.ID_COL, config.YEAR_COL] + feature_columns(merged) + [CURRENT_PEDRA_COL, PEDRA_TARGET_COL]
    out = merged[keep].dropna(subset=[PEDRA_TARGET_COL]).reset_index(drop=True)
    out[PEDRA_TARGET_COL] = out[PEDRA_TARGET_COL].astype(int)
    return out


def transition_matrix(df: pd.DataFrame, normalize: bool = False) -> pd.DataFrame:
    """Linhas = pedra em t, colunas = pedra em t+1 (contagens ou proporção por linha)."""
    tmp = df.dropna(subset=[CURRENT_PEDRA_COL])
    ct = pd.crosstab(
        tmp[CURRENT_PEDRA_COL].astype(int).map(dict(enumerate(PEDRAS))),
        tmp[PEDRA_TARGET_COL].map(dict(enumerate(PEDRAS))),
        normalize="index" if normalize else False,
    )
    ct = ct.reindex(index=list(PEDRAS), columns=list(PEDRAS), fill_value=0)
    ct.index.name, ct.columns.name = "pedra_t", "pedra_t+1"
    return ct


class RepeatCurrentPedra(ClassifierMixin, BaseEstimator):
    """Baseline: prevê que o estudante continua na pedra atual.

    Sem pedra em t, usa a classe mais frequente do treino.
    """

    def __init__(self, current_col: str = CURRENT_PEDRA_COL):
        self.current_col = current_col

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(CLASSES)
        self.fallback_ = int(pd.Series(y).mode().iloc[0])
        return self

    def predict(self, X):
        return X[self.current_col].astype("float").fillna(self.fallback_).astype(int).to_numpy()

    def predict_proba(self, X):
        pred = self.predict(X)
        proba = np.zeros((len(pred), len(self.classes_)))
        proba[np.arange(len(pred)), pred] = 1.0
        return proba


class OrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Classificação ordinal de Frank & Hall (2001).

    Ajusta K-1 classificadores binários para P(y > k) e obtém
    P(y = k) = P(y > k-1) - P(y > k), respeitando a ordem das pedras.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(CLASSES)
        base = self.estimator if self.estimator is not None else LogisticRegression(max_iter=1000)
        self.estimators_ = [clone(base).fit(X, (y > k).astype(int)) for k in self.classes_[:-1]]
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.estimators_])  # P(y > k)
        gt = np.minimum.accumulate(gt, axis=1)  # garante P(y>0) >= P(y>1) >= ...
        n = gt.shape[0]
        cum = np.hstack([np.ones((n, 1)), gt, np.zeros((n, 1))])
        return np.clip(cum[:, :-1] - cum[:, 1:], 0.0, 1.0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_models(features: list[str]) -> dict[str, Pipeline]:
    """Baselines e candidatos. X deve conter as features e a coluna CURRENT_PEDRA_COL."""
    rs = config.RANDOM_STATE
    return {
        # Baseline 1: repete a pedra atual (acerta todos que ficam, erra todos que mudam)
        "baseline_repete": Pipeline([("clf", RepeatCurrentPedra())]),
        # Baseline 2: só o INDE do ano t (a pedra é uma faixa do INDE)
        "baseline_inde": Pipeline(
            [("prep", make_preprocessor(["inde"])), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "cand_logreg": Pipeline(
            [("prep", make_preprocessor(features)), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "cand_ordinal": Pipeline(
            [("prep", make_preprocessor(features)),
             ("clf", OrdinalClassifier(LogisticRegression(max_iter=1000)))]
        ),
        "cand_hgb": Pipeline(
            [
                ("prep", make_preprocessor(features)),
                ("clf", HistGradientBoostingClassifier(
                    max_depth=3, learning_rate=0.05, max_iter=200, random_state=rs)),
            ]
        ),
    }


def evaluate(y_true, y_pred, y_current=None) -> dict[str, float]:
    """Métricas multiclasse. y_current (pedra em t) permite medir o acerto de quem muda de pedra."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=CLASSES)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)),
        "mae_faixas": float(np.mean(np.abs(y_true - y_pred))),
        "recall_quartzo": float(recall_score(y_true == 0, y_pred == 0, zero_division=0)),
    }
    if y_current is not None:
        cur = pd.Series(y_current).astype("float").to_numpy()
        changed = ~np.isnan(cur) & (cur != y_true)
        out["acerto_quem_muda"] = float(np.mean(y_pred[changed] == y_true[changed])) if changed.any() else float("nan")
        out["pct_muda"] = float(np.mean(changed))
    return out


def oof_predictions(model: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5):
    """Classes previstas out-of-fold, com folds agrupados por estudante."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros(len(y), dtype=int)
    for tr, va in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
    return oof


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(cm, index=[f"real_{p}" for p in PEDRAS], columns=[f"prev_{p}" for p in PEDRAS])
