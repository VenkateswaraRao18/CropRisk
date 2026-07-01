"""Time-based CV + spatial (leave-region-out) holdout evaluation.

Reports PR-AUC (primary, since positives are rare), ROC-AUC, Brier score
(calibration), precision & recall at an F1-optimal threshold chosen on the
same fold's predictions, and precision@k for the top-k highest-risk
location-days. Every model is always compared against the favorability
baseline -- beating it is the headline result (CLAUDE.md section 6).
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

from croprisk.config import settings
from croprisk.logging_config import get_logger
from croprisk.models.common import (
    FavorabilityBaseline,
    build_baseline_b,
    build_main_model,
    get_feature_columns,
    to_feature_matrix,
)

logger = get_logger(__name__)

MODEL_BUILDERS = {
    "favorability_baseline": FavorabilityBaseline,
    "logistic_regression": build_baseline_b,
    "lightgbm": build_main_model,
}


def _best_f1_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    if y_true.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[np.argmax(f1[:-1])])


def _precision_at_k(y_true: pd.Series, y_proba: np.ndarray, k: int) -> float:
    if k <= 0 or len(y_true) == 0:
        return float("nan")
    order = np.argsort(-y_proba)[:k]
    return float(np.asarray(y_true)[order].mean())


def compute_metrics(y_true: pd.Series, y_proba: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        pr_auc = float("nan")
        roc_auc = float("nan")
    else:
        pr_auc = average_precision_score(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)
    brier = brier_score_loss(y_true, y_proba)
    threshold = _best_f1_threshold(y_true, y_proba)
    preds = (y_proba >= threshold).astype(int)
    k = max(int(y_true.sum()), 1)
    return {
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "threshold": threshold,
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        f"precision_at_{k}": _precision_at_k(y_true, y_proba, k),
    }


def _mean_std(dicts: list[dict], key: str) -> tuple[float, float]:
    values = [d[key] for d in dicts if not np.isnan(d.get(key, np.nan))]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def time_series_cv(
    df: pd.DataFrame, model_name: str, n_splits: int = 5
) -> dict:
    df = df.sort_index()
    feature_columns = get_feature_columns(df)
    X = to_feature_matrix(df, feature_columns)
    y = df["label"]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        assert train_idx.max() < test_idx.min(), "TimeSeriesSplit must never train on future rows"
        model = MODEL_BUILDERS[model_name]()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        metrics = compute_metrics(y.iloc[test_idx], proba)
        metrics["fold"] = fold
        fold_results.append(metrics)

    summary = {"folds": fold_results}
    for key in ("pr_auc", "roc_auc", "brier_score", "precision", "recall"):
        mean, std = _mean_std(fold_results, key)
        summary[f"{key}_mean"] = mean
        summary[f"{key}_std"] = std
    return summary


def spatial_holdout(df: pd.DataFrame, model_name: str) -> dict:
    feature_columns = get_feature_columns(df)
    X = to_feature_matrix(df, feature_columns)
    y = df["label"]

    region_results = {}
    for region in df["region"].unique():
        test_mask = (df["region"] == region).to_numpy()
        train_mask = ~test_mask
        if y[test_mask].sum() == 0:
            logger.info("Skipping spatial holdout for %s: no positive labels", region)
            continue
        model = MODEL_BUILDERS[model_name]()
        model.fit(X[train_mask], y[train_mask])
        proba = model.predict_proba(X[test_mask])[:, 1]
        region_results[region] = compute_metrics(y[test_mask], proba)

    pr_aucs = [m["pr_auc"] for m in region_results.values() if not np.isnan(m["pr_auc"])]
    summary = {
        "by_region": region_results,
        "pr_auc_mean": float(np.mean(pr_aucs)) if pr_aucs else float("nan"),
        "pr_auc_std": float(np.std(pr_aucs)) if pr_aucs else float("nan"),
    }
    return summary


def run_evaluation() -> dict:
    from croprisk.models.conformal import run_conformal

    df = pd.read_parquet(settings.features_parquet)
    results: dict = {"time_cv": {}, "spatial_holdout": {}}

    for model_name in MODEL_BUILDERS:
        logger.info("Time-series CV: %s", model_name)
        results["time_cv"][model_name] = time_series_cv(df, model_name)
        logger.info("Spatial holdout: %s", model_name)
        results["spatial_holdout"][model_name] = spatial_holdout(df, model_name)

    for model_name, cv in results["time_cv"].items():
        logger.info(
            "%-22s time-CV PR-AUC=%.3f+-%.3f  ROC-AUC=%.3f  Brier=%.3f",
            model_name,
            cv["pr_auc_mean"],
            cv["pr_auc_std"],
            cv["roc_auc_mean"],
            cv["brier_score_mean"],
        )

    conformal = run_conformal()
    results["conformal"] = conformal["summary"]

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = settings.reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, default=float))
    logger.info("Wrote evaluation metrics to %s", metrics_path)
    return results


if __name__ == "__main__":
    run_evaluation()
