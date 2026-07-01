"""MAPIE split-conformal prediction sets for calibrated uncertainty.

Train / calibrate / test are three disjoint, chronologically ordered season
blocks (2021 / 2022 / 2023): the calibration set is always a period strictly
before the test period, never overlapping train, satisfying the "no future
leakage in calibration" requirement (CLAUDE.md section 8).
"""

import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier

from croprisk.config import settings
from croprisk.logging_config import get_logger
from croprisk.models.common import build_main_model, get_feature_columns, to_feature_matrix

logger = get_logger(__name__)


def _empirical_coverage(y_true: np.ndarray, predicted_sets: np.ndarray) -> float:
    """Fraction of test rows whose true label is inside its predicted set."""
    in_set = predicted_sets[np.arange(len(y_true)), y_true, 0]
    return float(in_set.mean())


def run_conformal(
    train_season: int = 2021,
    calib_season: int = 2022,
    test_season: int = 2023,
    target_coverage: float = settings.conformal_target_coverage,
) -> dict:
    df = pd.read_parquet(settings.features_parquet)
    feature_columns = get_feature_columns(df)

    train_df = df[df["season"] == train_season]
    calib_df = df[df["season"] == calib_season]
    test_df = df[df["season"] == test_season]

    X_train = to_feature_matrix(train_df, feature_columns)
    X_calib = to_feature_matrix(calib_df, feature_columns)
    X_test = to_feature_matrix(test_df, feature_columns)
    y_train, y_calib, y_test = train_df["label"], calib_df["label"], test_df["label"]

    base_model = build_main_model()
    base_model.fit(X_train, y_train)

    mapie_clf = SplitConformalClassifier(
        estimator=base_model,
        confidence_level=target_coverage,
        conformity_score="lac",
        prefit=True,
    )
    mapie_clf.conformalize(X_calib, y_calib)
    _, predicted_sets = mapie_clf.predict_set(X_test)

    empirical_coverage = _empirical_coverage(y_test.to_numpy(), predicted_sets)
    risk = base_model.predict_proba(X_test)[:, 1]
    band_includes_risk = predicted_sets[:, 1, 0]
    band_includes_no_risk = predicted_sets[:, 0, 0]

    result_df = pd.DataFrame(
        {
            "location_id": test_df["location_id"].to_numpy(),
            "label": y_test.to_numpy(),
            "risk": risk,
            "set_includes_outbreak": band_includes_risk,
            "set_includes_no_outbreak": band_includes_no_risk,
        },
        index=test_df.index,
    )

    summary = {
        "train_season": train_season,
        "calib_season": calib_season,
        "test_season": test_season,
        "target_coverage": target_coverage,
        "empirical_coverage": empirical_coverage,
        "n_test": int(len(y_test)),
    }
    logger.info(
        "Conformal: target coverage %.0f%%, empirical coverage %.1f%% on %d test rows",
        target_coverage * 100,
        empirical_coverage * 100,
        len(y_test),
    )
    return {"summary": summary, "predictions": result_df}


if __name__ == "__main__":
    run_conformal()
