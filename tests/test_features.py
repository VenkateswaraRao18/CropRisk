import numpy as np
import pandas as pd
import pytest

from croprisk.features.favorability import add_favorability
from croprisk.features.weather_features import (
    add_favorable_temp_day,
    add_gdd,
    add_humidity_spells,
    add_leaf_wetness,
    add_season,
    build_features_for_location,
    estimate_leaf_wetness_hours,
)


def _sample_weather(n_days: int = 40, start: str = "2021-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range(start, periods=n_days, freq="D")
    t2m = 15 + 5 * np.sin(np.linspace(0, 3, n_days)) + rng.normal(0, 0.5, n_days)
    df = pd.DataFrame(
        {
            "T2M": t2m,
            "T2M_MAX": t2m + 5,
            "T2M_MIN": t2m - 5,
            "T2MDEW": t2m - rng.uniform(0, 6, n_days),
            "RH2M": np.clip(
                70 + 20 * np.sin(np.linspace(0, 5, n_days)) + rng.normal(0, 3, n_days), 0, 100
            ),
            "PRECTOTCORR": rng.choice([0, 0, 0, 2.5, 8.0], size=n_days),
            "ALLSKY_SFC_SW_DWN": rng.uniform(8, 25, n_days),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def test_gdd_is_nonnegative_and_cumulative() -> None:
    df = add_season(_sample_weather())
    df = add_gdd(df, base_temp=7.0)
    assert (df["gdd_day"] >= 0).all()
    assert (df["gdd_cum"].diff().dropna() >= 0).all()


def test_gdd_resets_at_season_boundary() -> None:
    df = _sample_weather(n_days=10, start="2021-12-27")
    df = add_season(df)
    df = add_gdd(df)
    first_2022_idx = df.index.get_indexer([pd.Timestamp("2022-01-01")])[0]
    assert df["gdd_cum"].iloc[first_2022_idx] == pytest.approx(df["gdd_day"].iloc[first_2022_idx])


def test_leaf_wetness_hours_bounded() -> None:
    hours = estimate_leaf_wetness_hours(
        rh2m=pd.Series([100, 90, 70, 50]),
        t2m=pd.Series([15, 15, 15, 15]),
        t2mdew=pd.Series([15, 12, 10, 5]),
        precip=pd.Series([0, 0, 0, 0]),
    )
    assert (hours >= 0).all()
    assert (hours <= 24).all()
    assert hours.iloc[0] >= hours.iloc[2]


def test_leaf_wetness_precip_day_gets_minimum_hours() -> None:
    hours = estimate_leaf_wetness_hours(
        rh2m=pd.Series([50]), t2m=pd.Series([15]), t2mdew=pd.Series([5]), precip=pd.Series([5.0])
    )
    assert hours.iloc[0] >= 4


def test_humidity_spells_reset_on_break() -> None:
    df = pd.DataFrame(
        {"RH2M": [95, 95, 95, 40, 95, 95]},
        index=pd.date_range("2021-06-01", periods=6, freq="D"),
    )
    df = add_season(df)
    df = add_humidity_spells(df, threshold=90)
    assert list(df["humidity_spell_days"]) == [1, 2, 3, 0, 1, 2]


def test_humidity_spells_reset_at_season_boundary() -> None:
    df = pd.DataFrame(
        {"RH2M": [95, 95, 95, 95]},
        index=pd.to_datetime(["2021-12-30", "2021-12-31", "2022-01-01", "2022-01-02"]),
    )
    df = add_season(df)
    df = add_humidity_spells(df, threshold=90)
    assert list(df["humidity_spell_days"]) == [1, 2, 1, 2]


def test_favorable_temp_day_flags_range() -> None:
    df = pd.DataFrame({"T2M": [5, 10, 15, 24, 30]}, index=pd.date_range("2021-06-01", periods=5))
    df = add_favorable_temp_day(df)
    assert list(df["favorable_temp_day"]) == [0, 1, 1, 1, 0]


def test_smith_period_requires_two_consecutive_days() -> None:
    df = _sample_weather(n_days=20)
    df = add_season(df)
    df = add_gdd(df)
    df = add_leaf_wetness(df)
    df = add_favorability(df)
    assert df["smith_period"].dtype == bool
    true_idx = df.index[df["smith_period"]]
    for date in true_idx:
        prev_date = date - pd.Timedelta(days=1)
        assert prev_date in df.index
        assert bool(df.loc[prev_date, "smith_period"]) or (
            (df.loc[date, "T2M_MIN"] >= 10) and (df.loc[prev_date, "leaf_wetness_hours"] >= 11)
        )


def test_rolling_and_lag_features_present() -> None:
    df = build_features_for_location(_sample_weather(n_days=30))
    for w in [3, 5, 7, 10, 14]:
        assert f"temp_mean_{w}d" in df.columns
        assert f"wetness_sum_{w}d" in df.columns
    for lag in [1, 3, 7]:
        assert f"T2M_lag{lag}" in df.columns


def test_no_future_leakage_in_features() -> None:
    """Perturbing weather strictly after date d must not change any feature
    value computed at date d — the leakage guard also lives in
    test_no_leakage.py, duplicated here at the unit level."""
    base = _sample_weather(n_days=30)
    perturbed = base.copy()
    cutoff = 15
    perturbed.iloc[cutoff + 1 :] = perturbed.iloc[cutoff + 1 :] + 1000.0

    features_base = build_features_for_location(base)
    features_perturbed = build_features_for_location(perturbed)

    feature_cols = [c for c in features_base.columns if c not in ("season",)]
    pd.testing.assert_frame_equal(
        features_base.iloc[: cutoff + 1][feature_cols],
        features_perturbed.iloc[: cutoff + 1][feature_cols],
    )
