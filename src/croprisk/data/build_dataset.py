"""Join per-location daily weather with outbreak labels into one dataset.

The classification target `label` is 1 for a location-day d if an outbreak
was recorded at that location strictly within the next
`forecast_horizon_days` days (d, d + horizon] -- never on d itself or
earlier, so the label always looks forward and features (§5) always look
backward.
"""

import numpy as np
import pandas as pd

from croprisk.config import settings
from croprisk.data.outbreaks import load_outbreaks
from croprisk.data.power_client import fetch_all_locations
from croprisk.logging_config import get_logger

logger = get_logger(__name__)


def _label_within_horizon(
    dates: pd.DatetimeIndex, outbreak_dates: set, horizon: int
) -> np.ndarray:
    label = np.zeros(len(dates), dtype=int)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    for outbreak_date in outbreak_dates:
        for delta in range(1, horizon + 1):
            lead_date = outbreak_date - pd.Timedelta(days=delta)
            idx = date_to_idx.get(lead_date)
            if idx is not None:
                label[idx] = 1
    return label


def build_dataset(seasons: list[int] | None = None) -> pd.DataFrame:
    outbreaks = load_outbreaks()
    locations = pd.read_csv(settings.locations_csv)
    weather_by_location = fetch_all_locations(seasons=seasons)

    parts = []
    for _, loc in locations.iterrows():
        location_id = loc["location_id"]
        weather = weather_by_location.get(location_id)
        if weather is None:
            logger.warning("No cached weather for %s, skipping", location_id)
            continue
        weather = weather.copy()
        weather["location_id"] = location_id
        weather["region"] = loc["region"]

        loc_outbreak_dates = set(
            outbreaks.loc[outbreaks["location_id"] == location_id, "date"].dt.normalize()
        )
        weather["label"] = _label_within_horizon(
            weather.index, loc_outbreak_dates, settings.forecast_horizon_days
        )
        parts.append(weather)

    dataset = pd.concat(parts).sort_values(["location_id"]).sort_index()
    settings.interim_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(settings.dataset_parquet)
    logger.info(
        "Wrote %d location-day rows (%d positive) to %s",
        len(dataset),
        int(dataset["label"].sum()),
        settings.dataset_parquet,
    )
    return dataset


if __name__ == "__main__":
    build_dataset()
