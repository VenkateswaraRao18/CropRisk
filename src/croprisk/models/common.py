"""Shared feature selection and model-builder definitions for train/evaluate.

Three model families, all exposing the same fit / predict_proba interface:
- Baseline A: threshold-free favorability heuristic (no ML) -- the thing the
  ML must beat.
- Baseline B: scaled LogisticRegression.
- Main: LightGBM (falls back to HistGradientBoostingClassifier if the
  lightgbm import is unavailable in the runtime environment).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from croprisk.config import settings

NON_FEATURE_COLUMNS = {"location_id", "region", "label", "season"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]


def to_feature_matrix(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    X = df[feature_columns].copy()
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
    return X


class FavorabilityBaseline(BaseEstimator, ClassifierMixin):
    """Baseline A: no ML, just the favorability_score as a probability."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FavorabilityBaseline":
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = X["favorability_score"].fillna(0.0).clip(0, 1).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_baseline_b() -> Pipeline:
    """Baseline B: scaled LogisticRegression with class weighting."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=settings.random_state,
                ),
            ),
        ]
    )


def build_main_model() -> BaseEstimator:
    """Main model: LightGBM, calibrated with time-respecting CV; falls back
    to HistGradientBoostingClassifier if lightgbm isn't importable."""
    try:
        from lightgbm import LGBMClassifier

        base = LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=settings.random_state,
            verbosity=-1,
        )
    except (ImportError, OSError):
        # lightgbm's compiled extension can fail to load (e.g. missing
        # libomp on macOS) even when the package imports fine at the top of
        # this module; fall back to a dependency-free sklearn equivalent.
        from sklearn.ensemble import HistGradientBoostingClassifier

        base = HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=settings.random_state,
        )
    return CalibratedClassifierCV(base, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
