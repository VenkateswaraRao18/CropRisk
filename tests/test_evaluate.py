import numpy as np

from croprisk.models.evaluate import _precision_at_k, compute_metrics


def test_compute_metrics_keys_present() -> None:
    y_true = np.array([0, 0, 1, 0, 1, 0, 1, 0])
    y_proba = np.array([0.1, 0.2, 0.9, 0.05, 0.8, 0.4, 0.7, 0.3])
    metrics = compute_metrics(y_true, y_proba)
    for key in ("pr_auc", "roc_auc", "brier_score", "threshold", "precision", "recall"):
        assert key in metrics


def test_compute_metrics_perfect_separation_has_high_pr_auc() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.01, 0.02, 0.03, 0.9, 0.95, 0.99])
    metrics = compute_metrics(y_true, y_proba)
    assert metrics["pr_auc"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_compute_metrics_handles_no_positives() -> None:
    y_true = np.array([0, 0, 0, 0])
    y_proba = np.array([0.1, 0.2, 0.3, 0.4])
    metrics = compute_metrics(y_true, y_proba)
    assert np.isnan(metrics["pr_auc"])


def test_precision_at_k_top_predictions() -> None:
    y_true = np.array([0, 0, 1, 1, 0])
    y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.3])
    assert _precision_at_k(y_true, y_proba, k=2) == 1.0
    assert _precision_at_k(y_true, y_proba, k=5) == 0.4
