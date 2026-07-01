import pandas as pd

from croprisk.data.build_dataset import _label_within_horizon


def test_label_within_horizon_marks_lead_days() -> None:
    dates = pd.date_range("2021-06-01", periods=10, freq="D")
    outbreak_dates = {pd.Timestamp("2021-06-08")}
    label = _label_within_horizon(dates, outbreak_dates, horizon=3)
    # outbreak on June 8 -> lead days June 5, 6, 7 (delta=3,2,1) get label 1
    expected = [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert list(label) == expected


def test_label_within_horizon_excludes_outbreak_day_itself() -> None:
    dates = pd.date_range("2021-06-01", periods=5, freq="D")
    outbreak_dates = {pd.Timestamp("2021-06-03")}
    label = _label_within_horizon(dates, outbreak_dates, horizon=7)
    outbreak_idx = list(dates).index(pd.Timestamp("2021-06-03"))
    assert label[outbreak_idx] == 0


def test_label_within_horizon_no_outbreaks_is_all_zero() -> None:
    dates = pd.date_range("2021-06-01", periods=5, freq="D")
    label = _label_within_horizon(dates, set(), horizon=7)
    assert list(label) == [0, 0, 0, 0, 0]
