"""Transparent agronomic favorability baseline for late blight (Phytophthora
infestans) — the non-ML heuristic the trained models must beat.

Late blight favors ~10-24 C with prolonged high humidity / leaf wetness. This
module approximates the classic "Smith period": two consecutive days each
with T2M_MIN >= 10 C and an estimated >= 11h of RH >= 90%. NASA POWER is
daily, not hourly, so "hours RH >= 90%" reuses the same
`estimate_leaf_wetness_hours` approximation from `weather_features.py`
(dew-point-depression-damped RH ramp) rather than a second independent
formula — this is a documented approximation, not a measured quantity.
"""

import pandas as pd

from croprisk.config import settings


def add_favorability(df: pd.DataFrame) -> pd.DataFrame:
    """Adds `favorability_score` (0-1 continuous) and `smith_period` (bool).

    favorability_score blends temperature suitability (min temp warm enough,
    daily mean not too hot) with the estimated leaf-wetness hours, each
    weighted 50/50.

    smith_period is True on day d only if day d and day d-1 *both* satisfy the
    temp/wetness-hours condition — a two-day rolling check using only the
    current and prior day, so it stays backward-looking.
    """
    df = df.copy()

    temp_suitable = (df["T2M_MIN"] >= settings.smith_period_min_temp_c) & (
        df["T2M"] <= settings.favorable_temp_high_c
    )
    wetness_ok = (df["leaf_wetness_hours"] / 16).clip(lower=0, upper=1)
    df["favorability_score"] = 0.5 * temp_suitable.astype(float) + 0.5 * wetness_ok

    day_ok = temp_suitable & (df["leaf_wetness_hours"] >= settings.smith_period_min_rh_hours)
    df["smith_period"] = day_ok & day_ok.shift(1).fillna(False)
    return df
