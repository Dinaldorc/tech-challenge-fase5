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


class PlattCalibrator:
    """Calibração de Platt ajustada nas probabilidades out-of-fold do treino.

    Os modelos usam class_weight="balanced", que infla as probabilidades (no teste, média prevista de 31%
    para uma taxa real de 13%). A calibração é uma função logística crescente do logit da probabilidade
    original: preserva a ordem dos estudantes (PR-AUC, ROC-AUC e quem é sinalizado não mudam) e torna o
    valor interpretável como probabilidade. Ajustada só com dados do treino (previsões out-of-fold).
    """

    def __init__(self):
        self.model_ = None

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, proba, y):
        y = np.asarray(y).astype(int)
        z = self._logit(proba)
        if np.ptp(z) < 1e-9 or len(np.unique(y)) < 2:  # entrada constante (ex.: baseline_prior)
            self.model_ = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
            return self
        self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        if self.model_.coef_[0, 0] <= 0:  # nunca inverter a ordem do modelo original
            self.model_ = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        return self

    def transform(self, proba):
        if isinstance(self.model_, float):
            return np.full(len(np.asarray(proba)), self.model_)
        return self.model_.predict_proba(self._logit(proba))[:, 1]


def calibration_table(y_true, proba, n_bins: int = 5) -> pd.DataFrame:
    """Probabilidade média prevista x taxa observada por faixa (quantis da previsão)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    df["faixa"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    g = df.groupby("faixa").agg(n=("y", "size"), prevista=("p", "mean"), observada=("y", "mean"))
    return g.reset_index(drop=True)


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


# ---------------------------------------------------------------------------
# Análise por trajetória, incerteza e resumo operacional
# (só avaliação/relato: não alteram o quality gate nem a escolha do modelo)
# ---------------------------------------------------------------------------
TRAJECTORIES = {
    # (já em Quartzo no ano t?, Quartzo no ano t+1?) -> nome
    (True, 1): "permanece_quartzo",
    (False, 1): "cai_para_quartzo",
    (True, 0): "sai_do_quartzo",
    (False, 0): "fora_do_quartzo",
}


def trajectory_labels(pedra_t, y_true) -> pd.Series:
    """Classifica cada estudante pela trajetória t -> t+1 em relação à Pedra Quartzo.

    Sem pedra conhecida em t (ex.: "INCLUIR") -> "pedra_t_desconhecida".
    """
    pedra_t = pd.Series(pedra_t).reset_index(drop=True)
    y = pd.Series(np.asarray(y_true)).astype(int)
    was_q = pedra_t == config.QUARTZO
    labels = [TRAJECTORIES[(bool(q), int(t))] for q, t in zip(was_q, y)]
    return pd.Series(labels).where(pedra_t.notna(), "pedra_t_desconhecida")


def trajectory_report(pedra_t, y_true, proba, threshold: float) -> pd.DataFrame:
    """Quantos de cada trajetória o modelo sinaliza.

    Para quem está em Quartzo em t+1 a taxa é o recall do grupo; para os demais é a taxa de alarme.
    A queda é detalhada pela pedra de origem (de onde o estudante está caindo).
    """
    flagged = np.asarray(proba) >= threshold
    df = pd.DataFrame({
        "trajetoria": trajectory_labels(pedra_t, y_true),
        "pedra_t": pd.Series(pedra_t).reset_index(drop=True).fillna("desconhecida"),
        "sinalizado": flagged,
    })
    order = ["permanece_quartzo", "cai_para_quartzo", "sai_do_quartzo", "fora_do_quartzo", "pedra_t_desconhecida"]
    rows = []
    for traj in order:
        g = df[df.trajetoria == traj]
        if len(g):
            rows.append({"trajetoria": traj, "origem": "todas", "n": len(g),
                         "sinalizados": int(g.sinalizado.sum()), "taxa_sinalizados": float(g.sinalizado.mean())})
        if traj == "cai_para_quartzo":
            for origem in ["agata", "ametista", "topazio"]:
                h = g[g.pedra_t == origem]
                if len(h):
                    rows.append({"trajetoria": traj, "origem": origem, "n": len(h),
                                 "sinalizados": int(h.sinalizado.sum()),
                                 "taxa_sinalizados": float(h.sinalizado.mean())})
    return pd.DataFrame(rows)


def trajectory_metrics(pedra_t, y_true, proba, threshold: float) -> dict[str, float]:
    """Recall separado em permanência e queda, e a precisão do sinal entre os que caem."""
    traj = trajectory_labels(pedra_t, y_true).to_numpy()
    flagged = np.asarray(proba) >= threshold

    def rate(mask):
        return float(flagged[mask].mean()) if mask.any() else float("nan")

    not_q_in_t = np.isin(traj, ["cai_para_quartzo", "fora_do_quartzo"])
    return {
        "recall_permanece": rate(traj == "permanece_quartzo"),
        "recall_queda": rate(traj == "cai_para_quartzo"),
        # entre quem NÃO está em Quartzo hoje e foi sinalizado, quantos de fato caem
        "precisao_queda": float((traj[not_q_in_t & flagged] == "cai_para_quartzo").mean())
        if (not_q_in_t & flagged).any() else float("nan"),
        "alarme_fora_do_quartzo": rate(traj == "fora_do_quartzo"),
    }


def _all_metrics(y, p, thr, pedra_t) -> dict[str, float]:
    m = evaluate(y, p, thr)
    m.update(trajectory_metrics(pedra_t, y, p, thr))
    return m


def bootstrap_metrics(y_true, proba, threshold: float, pedra_t, n_boot: int = 1000,
                      seed: int = config.RANDOM_STATE, ci: float = 0.95) -> pd.DataFrame:
    """Intervalo de confiança por bootstrap (reamostra estudantes do teste com reposição)."""
    y, p, pt = np.asarray(y_true), np.asarray(proba), pd.Series(pedra_t).reset_index(drop=True)
    point = _all_metrics(y, p, threshold, pt)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(_all_metrics(y[idx], p[idx], threshold, pt.iloc[idx].reset_index(drop=True)))
    draws = pd.DataFrame(draws)
    a = (1 - ci) / 2
    keys = ["pr_auc", "recall", "precision", "brier", "recall_permanece", "recall_queda", "precisao_queda"]
    return pd.DataFrame([{"metrica": k, "valor": point[k],
                          "ic_inf": float(np.nanquantile(draws[k], a)),
                          "ic_sup": float(np.nanquantile(draws[k], 1 - a))} for k in keys])


def bootstrap_difference(y_true, proba_a, proba_b, n_boot: int = 1000, seed: int = config.RANDOM_STATE,
                         ci: float = 0.95) -> dict[str, float]:
    """PR-AUC(a) - PR-AUC(b) com bootstrap pareado (mesmos estudantes nas duas medidas)."""
    y, pa, pb = np.asarray(y_true), np.asarray(proba_a), np.asarray(proba_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(average_precision_score(y[idx], pa[idx]) - average_precision_score(y[idx], pb[idx]))
    diffs = np.asarray(diffs)
    a = (1 - ci) / 2
    return {
        "diferenca_pr_auc": float(average_precision_score(y, pa) - average_precision_score(y, pb)),
        "ic_inf": float(np.quantile(diffs, a)),
        "ic_sup": float(np.quantile(diffs, 1 - a)),
        "prob_a_melhor": float(np.mean(diffs > 0)),
    }


def operational_summary(pedra_t, y_true, proba, threshold: float) -> dict[str, float]:
    """Os números do modelo traduzidos para a rotina da equipe pedagógica (por ciclo avaliado)."""
    y = np.asarray(y_true).astype(int)
    flagged = np.asarray(proba) >= threshold
    traj = trajectory_labels(pedra_t, y).to_numpy()
    falls, stays = traj == "cai_para_quartzo", traj == "permanece_quartzo"
    return {
        "estudantes_avaliados": int(len(y)),
        "estudantes_sinalizados": int(flagged.sum()),
        "pct_sinalizados": float(flagged.mean()),
        "acertos_por_100_sinalizados": float(100 * y[flagged].mean()) if flagged.any() else float("nan"),
        "quartzo_em_t1": int(y.sum()),
        "permanecem_quartzo": int(stays.sum()),
        "permanencias_sinalizadas": int((stays & flagged).sum()),
        "caem_para_quartzo": int(falls.sum()),
        "quedas_sinalizadas": int((falls & flagged).sum()),
        "quedas_nao_sinalizadas": int((falls & ~flagged).sum()),
    }


# ---------------------------------------------------------------------------
# Comparação com regras fixas de INDE (o que a equipe faria sem modelo)
# ---------------------------------------------------------------------------
def learned_inde_cut(model, calibrator, threshold: float, all_features: list[str]) -> float | None:
    """INDE abaixo do qual o modelo sinaliza, se ele usar só o INDE (logística univariada = corte no INDE).

    Retorna None para modelos com mais de uma feature (não existe um corte único).
    """
    if used_features(model) != ["inde"]:
        return None
    grid = np.round(np.arange(0.0, 10.0005, 0.005), 3)
    X = pd.DataFrame({c: np.nan for c in all_features}, index=range(len(grid)))
    X["inde"] = grid
    p = model.predict_proba(X[all_features])[:, 1]
    if calibrator is not None:
        p = calibrator.transform(p)
    flagged = p >= threshold
    if flagged.all() or not flagged.any():
        return None
    return float(grid[np.argmax(~flagged)])  # primeiro INDE (crescente) que deixa de ser sinalizado


def inde_rule_comparison(df: pd.DataFrame, y_true, cuts: list[float], learned_cut: float | None = None) -> pd.DataFrame:
    """Sinalizar quem tem INDE < corte: volume, recall, precisão e recall por trajetória."""
    y = np.asarray(y_true).astype(int)
    traj = trajectory_labels(df["pedra"], y).to_numpy()
    rules = [(f"INDE < {c:g}", c) for c in cuts]
    if learned_cut is not None:
        rules.append((f"modelo (corte aprendido no treino: INDE < {learned_cut:.2f})", learned_cut))
    rows = []
    for nome, c in sorted(rules, key=lambda r: r[1]):
        flag = (df["inde"] < c).to_numpy()
        tp = int((flag & (y == 1)).sum())
        falls, stays = traj == "cai_para_quartzo", traj == "permanece_quartzo"
        rows.append({
            "regra": nome, "sinalizados": int(flag.sum()),
            "recall": tp / y.sum() if y.sum() else float("nan"),
            "precisao": tp / flag.sum() if flag.sum() else float("nan"),
            "quedas_antecipadas": f"{int((flag & falls).sum())}/{int(falls.sum())}",
            "recall_queda": float((flag & falls).sum() / falls.sum()) if falls.any() else float("nan"),
            "recall_permanece": float((flag & stays).sum() / stays.sum()) if stays.any() else float("nan"),
        })
    return pd.DataFrame(rows)
