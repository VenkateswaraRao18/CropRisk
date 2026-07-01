"""Domain-informed weather features: GDD, estimated leaf-wetness hours,
consecutive high-humidity spells, plus supporting rolling/lag features.

Every function takes a single location's daily weather DataFrame (sorted by
date, indexed by date) and returns it with new columns added. All windows are
backward-looking only (a feature at date d may use weather from d and earlier,
never later) so that features are safe to compute independently of the
train/test split. Accumulating features (gdd_cum, humidity_spell_days) reset
at season boundaries, where a season defaults to the calendar year.
"""

import numpy as np
import pandas as pd

from croprisk.config import settings


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each row with a season id (default: calendar year) so accumulating
    features can reset at season boundaries."""
    df = df.copy()
    df["season"] = df.index.year
    return df


def add_gdd(df: pd.DataFrame, base_temp: float = settings.gdd_base_temp_c) -> pd.DataFrame:
    """Daily growing degree-days and season-cumulative GDD.

    gdd_day = max(0, (T2M_MAX + T2M_MIN) / 2 - base_temp)
    """
    df = df.copy()
    df["gdd_day"] = ((df["T2M_MAX"] + df["T2M_MIN"]) / 2 - base_temp).clip(lower=0)
    df["gdd_cum"] = df.groupby("season")["gdd_day"].cumsum()
    return df


def estimate_leaf_wetness_hours(
    rh2m: pd.Series,
    t2m: pd.Series,
    t2mdew: pd.Series,
    precip: pd.Series,
) -> pd.Series:
    """Estimate daily leaf-wetness duration in hours from daily-mean weather.

    This is an ESTIMATE: NASA POWER has no true wetness-duration sensor. The
    proxy combines two effects believed to correlate with canopy wetness:
    - Relative humidity ramp: hours scale linearly from 0h at RH2M<=70% to a
      cap of 16h at RH2M>=100%, since sustained high daily-mean RH implies a
      long overnight/dawn period near saturation.
    - Dew-point depression damping: a small gap between air temp and dew
      point (T2M - T2MDEW) means air is close to saturation, supporting the
      RH-based estimate; a large gap (dry air) suppresses it toward zero.
    Any day with measurable precipitation is assumed wet for at least 4 hours
    regardless of the RH ramp (rain wets the canopy directly).
    """
    dew_point_depression = t2m - t2mdew
    rh_hours = ((rh2m - 70) / 30 * 16).clip(lower=0, upper=16)
    depression_factor = (1 - dew_point_depression / 8).clip(lower=0, upper=1)
    hours = rh_hours * depression_factor
    precip_hours = np.where(precip > 0, 4, 0)
    return (hours + precip_hours).clip(lower=0, upper=24)


def add_leaf_wetness(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["leaf_wetness_hours"] = estimate_leaf_wetness_hours(
        df["RH2M"], df["T2M"], df["T2MDEW"], df["PRECTOTCORR"]
    )
    return df


def add_humidity_spells(
    df: pd.DataFrame, threshold: float = settings.high_humidity_threshold_pct
) -> pd.DataFrame:
    """Running count of consecutive days with RH2M >= threshold, resetting on
    any day that breaks the streak or crosses a season boundary, plus a
    trailing 14-day max of that running count."""
    df = df.copy()
    is_humid = df["RH2M"] >= threshold
    season_change = df["season"] != df["season"].shift(1)
    breaks_streak = (~is_humid) | season_change
    streak_id = breaks_streak.cumsum()
    df["humidity_spell_days"] = is_humid.groupby(streak_id).cumsum()
    df["spell_max_last_14d"] = df["humidity_spell_days"].rolling(window=14, min_periods=1).max()
    return df


def add_favorable_temp_day(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["favorable_temp_day"] = (
        (df["T2M"] >= settings.favorable_temp_low_c) & (df["T2M"] <= settings.favorable_temp_high_c)
    ).astype(int)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """Trailing rolling aggregates (backward-looking; pandas rolling windows
    are trailing by construction, never centered)."""
    df = df.copy()
    windows = windows or settings.rolling_windows
    for w in windows:
        df[f"temp_mean_{w}d"] = df["T2M"].rolling(w, min_periods=1).mean()
        df[f"rh_mean_{w}d"] = df["RH2M"].rolling(w, min_periods=1).mean()
        df[f"precip_sum_{w}d"] = df["PRECTOTCORR"].rolling(w, min_periods=1).sum()
        df[f"wetness_sum_{w}d"] = df["leaf_wetness_hours"].rolling(w, min_periods=1).sum()
        df[f"favorable_days_{w}d"] = df["favorable_temp_day"].rolling(w, min_periods=1).sum()
    return df


def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    df = df.copy()
    lags = lags or settings.lag_days
    for col in ("T2M", "RH2M", "PRECTOTCORR", "leaf_wetness_hours", "gdd_day"):
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def build_features_for_location(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature pipeline to one location's sorted daily weather."""
    from croprisk.features.favorability import add_favorability

    df = add_season(df)
    df = add_gdd(df)
    df = add_leaf_wetness(df)
    df = add_humidity_spells(df)
    df = add_favorable_temp_day(df)
    df = add_favorability(df)
    df = add_rolling_features(df)
    df = add_lag_features(df)
    return df


def build_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Apply the feature pipeline per location and persist to processed/."""
    from croprisk.logging_config import get_logger

    logger = get_logger(__name__)

    parts = []
    for location_id, group in dataset.groupby("location_id", sort=False):
        group = group.sort_index()
        featured = build_features_for_location(group.drop(columns=["location_id"]))
        featured["location_id"] = location_id
        parts.append(featured)

    result = pd.concat(parts).sort_values(["location_id"]).sort_index()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(settings.features_parquet)
    logger.info("Wrote %d feature rows to %s", len(result), settings.features_parquet)
    return result
