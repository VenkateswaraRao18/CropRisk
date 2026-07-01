"""On-demand model-comparison helpers for the Streamlit demo: PR curves,
calibration curves, and permutation feature importance -- all computed on
the same train=2021 / test=2023 season split `conformal.py` uses.
"""

import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve

from croprisk.config import settings
from croprisk.models.common import (
    FavorabilityBaseline,
    build_baseline_b,
    build_main_model,
    get_feature_columns,
    to_feature_matrix,
)

MODEL_BUILDERS = {
    "favorability_baseline": FavorabilityBaseline,
    "logistic_regression": build_baseline_b,
    "lightgbm": build_main_model,
}


def _train_test_split(train_season: int, test_season: int):
    df = pd.read_parquet(settings.features_parquet)
    feature_columns = get_feature_columns(df)
    train_df = df[df["season"] == train_season]
    test_df = df[df["season"] == test_season]
    X_train = to_feature_matrix(train_df, feature_columns)
    X_test = to_feature_matrix(test_df, feature_columns)
    return X_train, train_df["label"], X_test, test_df["label"], feature_columns


def compute_pr_curves(train_season: int = 2021, test_season: int = 2023) -> dict:
    X_train, y_train, X_test, y_test, _ = _train_test_split(train_season, test_season)
    curves = {}
    for name, builder in MODEL_BUILDERS.items():
        model = builder()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, proba)
        curves[name] = {"precision": precision, "recall": recall}
    return curves


def compute_calibration_curve(
    model_name: str = "lightgbm",
    train_season: int = 2021,
    test_season: int = 2023,
    n_bins: int = 8,
) -> dict:
    X_train, y_train, X_test, y_test, _ = _train_test_split(train_season, test_season)
    model = MODEL_BUILDERS[model_name]()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=n_bins, strategy="quantile")
    return {"prob_true": prob_true, "prob_pred": prob_pred}


def compute_feature_importance(
    train_season: int = 2021, test_season: int = 2023, n_repeats: int = 10
) -> pd.DataFrame:
    X_train, y_train, X_test, y_test, feature_columns = _train_test_split(train_season, test_season)
    model = build_main_model()
    model.fit(X_train, y_train)
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=settings.random_state,
    )
    return (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
