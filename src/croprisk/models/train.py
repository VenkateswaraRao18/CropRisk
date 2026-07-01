"""Fit the production models on the full processed dataset and save artifacts.

These are the models served by the Streamlit demo and used to render the
report figures -- honest generalization numbers come from `evaluate.py`'s
time-CV / spatial-holdout splits, not from these full-data fits.
"""

import joblib
import pandas as pd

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


def train_models(df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = pd.read_parquet(settings.features_parquet)

    feature_columns = get_feature_columns(df)
    X = to_feature_matrix(df, feature_columns)
    y = df["label"]

    models = {}
    for name, builder in MODEL_BUILDERS.items():
        logger.info("Fitting %s on %d rows (%d positive)", name, len(X), int(y.sum()))
        model = builder()
        model.fit(X, y)
        models[name] = model

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = settings.models_dir / "models.joblib"
    joblib.dump({"models": models, "feature_columns": feature_columns}, artifact_path)
    logger.info("Saved %d model artifacts to %s", len(models), artifact_path)
    return models


if __name__ == "__main__":
    train_models()
