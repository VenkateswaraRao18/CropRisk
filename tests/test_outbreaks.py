import pandas as pd
import pytest

from croprisk.data.outbreaks import load_outbreaks


def _write_csv(tmp_path, rows: list[dict]):
    path = tmp_path / "outbreaks.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_outbreaks_parses_dates(tmp_path) -> None:
    path = _write_csv(
        tmp_path,
        [
            {
                "date": "2021-06-01",
                "location_id": "loc_a",
                "state": "ME",
                "county": "Aroostook",
                "lat": 46.7,
                "lon": -68.3,
                "host": "potato",
                "source": "usablight_curated",
            }
        ],
    )
    df = load_outbreaks(path)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_load_outbreaks_missing_column_raises(tmp_path) -> None:
    path = _write_csv(tmp_path, [{"date": "2021-06-01", "location_id": "loc_a"}])
    with pytest.raises(ValueError, match="missing required columns"):
        load_outbreaks(path)


def test_load_outbreaks_warns_on_synthetic_source(tmp_path, caplog) -> None:
    path = _write_csv(
        tmp_path,
        [
            {
                "date": "2021-06-01",
                "location_id": "loc_a",
                "state": "ME",
                "county": "Aroostook",
                "lat": 46.7,
                "lon": -68.3,
                "host": "potato",
                "source": "synthetic_placeholder",
            }
        ],
    )
    with caplog.at_level("WARNING"):
        load_outbreaks(path)
    assert "SYNTHETIC PLACEHOLDER" in caplog.text
