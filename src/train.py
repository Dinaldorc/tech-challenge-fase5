"""Treino, avaliação, escolha de limiar e quality gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src import config
from src.features import make_preprocessor


def build_models(features: list[str]) -> dict[str, Pipeline]:
    """Baselines + candidatos. Todos compartilham o mesmo pré-processamento."""
    rs = config.RANDOM_STATE
    models = {
        # Baseline 1: prevê a prevalência (PR-AUC ~= taxa de positivos)
        "baseline_prior": Pipeline(
            [("prep", make_preprocessor(features)), ("clf", DummyClassifier(strategy="prior"))]
        ),
        # Baseline 2: regra simples — regressão logística só com o INDE do ano corrente
        "baseline_inde": Pipeline(
            [
                ("prep", make_preprocessor(["inde"])),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
            ]
        ),
        # Baseline 3: regra simples só com a defasagem do ano corrente (sinal acadêmico isolado)
        "baseline_defasagem": Pipeline(
            [
                ("prep", make_preprocessor(["defasagem"])),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
            ]
        ),
    }
    base_features = [f for f in features if f not in config.TREND_FEATURES]
    has_trend = len(base_features) < len(features)
    # Candidatos sem tendência (só o ano t) e, se houver, com tendência (t-1 -> t).
    # O melhor é escolhido pela CV do treino; o teste é usado uma única vez.
    for suffix, feats in [("", base_features)] + ([("_tend", features)] if has_trend else []):
        models[f"cand_logreg{suffix}"] = Pipeline(
            [
                ("prep", make_preprocessor(feats)),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)),
            ]
        )
        models[f"cand_rf{suffix}"] = Pipeline(
            [
                ("prep", make_preprocessor(feats)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=rs
                    ),
                ),
            ]
        )
        models[f"cand_hgb{suffix}"] = Pipeline(
            [
                ("prep", make_preprocessor(feats)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=rs
                    ),
                ),
            ]
        )
    return models


def used_features(model: Pipeline) -> list[str]:
    """Features que o pipeline realmente consome (as que o modelo servido deve exigir)."""
    return list(model.named_steps["prep"].transformers[0][2])


def oof_predictions(model: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5):
    """Probabilidades out-of-fold com folds agrupados por estudante (sem vazamento entre anos)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def choose_threshold(y_true, proba, target_recall: float = config.TARGET_RECALL_FOR_THRESHOLD) -> float:
    """Maior limiar que ainda garante o recall-alvo (prioriza não perder quem precisa de apoio)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return 0.5
    return float(thresholds[ok[-1]])


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "pr_auc": float(average_precision_score(y_true, proba)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, proba)) if has_both else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
        "prevalence": float(np.mean(y_true)),
    }


def quality_gate(candidate: dict, best_baseline: dict, criteria: dict = config.QUALITY_GATE) -> tuple[bool, list[dict]]:
    """Aplica os critérios definidos previamente em config.QUALITY_GATE."""
    checks = [
        {
            "criterio": "ganho PR-AUC sobre melhor baseline",
            "valor": candidate["pr_auc"] - best_baseline["pr_auc"],
            "limite": criteria["min_gain_over_baseline_pr_auc"],
            "ok": candidate["pr_auc"] - best_baseline["pr_auc"] >= criteria["min_gain_over_baseline_pr_auc"],
        },
        {"criterio": "recall mínimo", "valor": candidate["recall"], "limite": criteria["min_recall"],
         "ok": candidate["recall"] >= criteria["min_recall"]},
        {"criterio": "precisão mínima", "valor": candidate["precision"], "limite": criteria["min_precision"],
         "ok": candidate["precision"] >= criteria["min_precision"]},
        {"criterio": "Brier máximo", "valor": candidate["brier"], "limite": criteria["max_brier"],
         "ok": candidate["brier"] <= criteria["max_brier"]},
    ]
    passed = all(c["ok"] and not np.isnan(c["valor"]) for c in checks)
    return passed, checks


def absolute_checks(metrics: dict, prior: dict, criteria: dict = config.QUALITY_GATE) -> tuple[bool, list[dict]]:
    """Critérios que não dependem de comparar com outro baseline (usados no fallback da regra v2)."""
    gain = metrics["pr_auc"] - prior["pr_auc"]
    checks = [
        {"criterio": "ganho PR-AUC sobre baseline_prior", "valor": gain,
         "limite": criteria["min_gain_over_baseline_pr_auc"],
         "ok": gain >= criteria["min_gain_over_baseline_pr_auc"]},
        {"criterio": "recall mínimo", "valor": metrics["recall"], "limite": criteria["min_recall"],
         "ok": metrics["recall"] >= criteria["min_recall"]},
        {"criterio": "precisão mínima", "valor": metrics["precision"], "limite": criteria["min_precision"],
         "ok": metrics["precision"] >= criteria["min_precision"]},
        {"criterio": "Brier máximo", "valor": metrics["brier"], "limite": criteria["max_brier"],
         "ok": metrics["brier"] <= criteria["max_brier"]},
    ]
    passed = all(c["ok"] and not np.isnan(c["valor"]) for c in checks)
    return passed, checks


def promotion_decision(test_metrics: dict[str, dict], candidate: str,
                       fallback_order: list[str] = config.FALLBACK_ORDER,
                       criteria: dict = config.QUALITY_GATE) -> dict:
    """Aplica a regra de promoção v2 (ver config.FALLBACK_ORDER).

    test_metrics: métricas no teste de cada modelo avaliado (baselines + candidato).
    Retorna o modelo promovido (ou None), a regra que decidiu e todas as verificações.
    """
    baselines = [n for n in test_metrics if n.startswith("baseline") and n != "baseline_prior"]
    best_base = max(baselines, key=lambda n: test_metrics[n]["pr_auc"])
    cand_ok, cand_checks = quality_gate(test_metrics[candidate], test_metrics[best_base], criteria)
    decision = {
        "candidate": candidate,
        "best_baseline": best_base,
        "candidate_passed": bool(cand_ok),
        "checks": cand_checks,
        "fallback_checks": {},
        "promoted": candidate if cand_ok else None,
        "rule": "candidato aprovado no gate" if cand_ok else None,
    }
    if cand_ok:
        return decision
    for name in fallback_order:
        if name not in test_metrics:
            continue
        ok, checks = absolute_checks(test_metrics[name], test_metrics["baseline_prior"], criteria)
        decision["fallback_checks"][name] = checks
        if ok:
            decision["promoted"] = name
            decision["rule"] = "fallback v2: modelo mais simples que cumpre os critérios absolutos"
            return decision
    decision["rule"] = "nenhum modelo cumpre os critérios: nada promovido"
    return decision


def segment_report(df: pd.DataFrame, y_true, proba, threshold: float, segment_col: str = "fase") -> pd.DataFrame:
    """Métricas por segmento para evitar que a média esconda erros relevantes."""
    rows = []
    tmp = df[[segment_col]].copy()
    tmp["y"] = np.asarray(y_true)
    tmp["p"] = np.asarray(proba)
    for seg, g in tmp.groupby(segment_col):
        if len(g) < 10:
            continue
        m = evaluate(g["y"].values, g["p"].values, threshold)
        rows.append({segment_col: seg, "n": len(g), **m})
    return pd.DataFrame(rows)
