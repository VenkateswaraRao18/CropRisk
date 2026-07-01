import json
from pathlib import Path

import numpy as np
import pytest

from croprisk.data.power_client import _parse_power_payload

FIXTURE = Path(__file__).parent / "fixtures" / "power_sample.json"


@pytest.fixture
def sample_payload() -> dict:
    return json.loads(FIXTURE.read_text())


def test_parse_power_payload_indexes_by_date(sample_payload: dict) -> None:
    df = _parse_power_payload(sample_payload)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2021-04-01", "2021-04-02", "2021-04-03"]
    assert df.index.name == "date"


def test_parse_power_payload_converts_columns(sample_payload: dict) -> None:
    df = _parse_power_payload(sample_payload)
    expected_cols = {
        "T2M",
        "T2M_MAX",
        "T2M_MIN",
        "T2MDEW",
        "RH2M",
        "PRECTOTCORR",
        "ALLSKY_SFC_SW_DWN",
    }
    assert expected_cols.issubset(set(df.columns))


def test_parse_power_payload_missing_sentinel_becomes_nan(sample_payload: dict) -> None:
    df = _parse_power_payload(sample_payload)
    last_row = df.iloc[-1]
    assert last_row.isna().all()
    assert not np.any(df.to_numpy() == -999)


def test_parse_power_payload_values_are_correct(sample_payload: dict) -> None:
    df = _parse_power_payload(sample_payload)
    assert df.loc["2021-04-02", "RH2M"] == pytest.approx(91.2)
    assert df.loc["2021-04-01", "T2M"] == pytest.approx(8.5)
