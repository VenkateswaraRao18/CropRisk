"""Critical leakage guard (see CLAUDE.md section 7).

Two invariants are enforced here:
1. Feature values at date d must not change if weather strictly after d is
   perturbed (backward-looking windows only).
2. `TimeSeriesSplit`-based CV folds never place a later date in the training
   fold for a test fold of earlier dates.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from croprisk.features.weather_features import build_features_for_location


def _sample_weather(n_days: int = 40, start: str = "2021-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range(start, periods=n_days, freq="D")
    t2m = 16 + 4 * np.sin(np.linspace(0, 4, n_days)) + rng.normal(0, 0.5, n_days)
    df = pd.DataFrame(
        {
            "T2M": t2m,
            "T2M_MAX": t2m + 6,
            "T2M_MIN": t2m - 6,
            "T2MDEW": t2m - rng.uniform(0, 6, n_days),
            "RH2M": np.clip(
                75 + 15 * np.sin(np.linspace(0, 6, n_days)) + rng.normal(0, 3, n_days), 0, 100
            ),
            "PRECTOTCORR": rng.choice([0, 0, 0, 3.0, 9.0], size=n_days),
            "ALLSKY_SFC_SW_DWN": rng.uniform(8, 25, n_days),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def test_feature_values_unaffected_by_future_perturbation() -> None:
    base = _sample_weather()
    perturbed = base.copy()
    cutoff = 20
    perturbed.iloc[cutoff + 1 :] = perturbed.iloc[cutoff + 1 :] * 3 + 500.0

    feat_base = build_features_for_location(base)
    feat_perturbed = build_features_for_location(perturbed)

    feature_cols = [c for c in feat_base.columns if c != "season"]
    pd.testing.assert_frame_equal(
        feat_base.iloc[: cutoff + 1][feature_cols],
        feat_perturbed.iloc[: cutoff + 1][feature_cols],
    )


def test_timeseries_split_never_trains_on_future_rows() -> None:
    n = 100
    tscv = TimeSeriesSplit(n_splits=5)
    for train_idx, test_idx in tscv.split(np.arange(n)):
        assert train_idx.max() < test_idx.min()
