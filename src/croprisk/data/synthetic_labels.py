"""Generate PLACEHOLDER outbreak labels so the pipeline is runnable end to end
before real USABlight curation is done.

THIS IS NOT REAL GROUND TRUTH. Every row is tagged
`source=synthetic_placeholder` and every row's date is derived from the real,
cached NASA POWER weather for that location via the favorability heuristic
(Smith-period days) plus a region susceptibility multiplier and a random
incubation delay -- so labels correlate with weather the way real blight
would, but they are not observed outbreaks. See
`data/external/SYNTHETIC_DATA_NOTICE.md`. Per CLAUDE.md section 4.2/13, the
number that goes on the resume must come from real curated labels; this
module exists only to unblock M3-M8 development and demoing.
"""

import numpy as np
import pandas as pd

from croprisk.config import settings
from croprisk.data.power_client import fetch_all_locations
from croprisk.features.weather_features import build_features_for_location
from croprisk.logging_config import get_logger

logger = get_logger(__name__)

# Rough relative susceptibility to late blight by region, used only to shape
# the synthetic label distribution (humid/temperate regions higher, arid
# regions lower) so the placeholder data has a plausible spatial pattern.
REGION_SUSCEPTIBILITY = {
    "northeast": 1.0,
    "midwest": 0.9,
    "mountain_west": 0.5,
    "southeast": 0.8,
    "west_coast": 0.7,
    "mid_atlantic": 0.9,
    "northern_plains": 0.3,
    "pacific_northwest_arid": 0.15,
}

# Calibrated (via a one-off scan of the actual 8 locations x 2021-2023
# favorability scores) so the resulting label count lands in the same
# 80-250-event ballpark CLAUDE.md targets for real curated data.
BASE_EVENT_RATE = 0.325
FAVORABILITY_POWER = 4
INCUBATION_DAYS_RANGE = (4, 10)
MIN_DAYS_BETWEEN_EVENTS_PER_LOCATION = 14


def generate_synthetic_outbreaks(
    seasons: list[int] | None = None, seed: int | None = None
) -> pd.DataFrame:
    seasons = seasons or [2021, 2022, 2023]
    seed = settings.random_state if seed is None else seed
    rng = np.random.default_rng(seed)

    locations = pd.read_csv(settings.locations_csv)
    weather_by_location = fetch_all_locations(seasons=seasons)

    records = []
    for _, loc in locations.iterrows():
        weather = weather_by_location[loc["location_id"]]
        featured = build_features_for_location(weather)
        multiplier = REGION_SUSCEPTIBILITY.get(loc["region"], 0.5)
        county, _, state = loc["name"].partition(",")

        favorability = featured["favorability_score"].fillna(0.0)
        event_probability = BASE_EVENT_RATE * multiplier * favorability**FAVORABILITY_POWER

        last_event_day = None
        for day, p in event_probability.items():
            if last_event_day is not None and (day - last_event_day).days < (
                MIN_DAYS_BETWEEN_EVENTS_PER_LOCATION
            ):
                continue
            if rng.random() >= p:
                continue
            delay = int(rng.integers(*INCUBATION_DAYS_RANGE))
            onset = day + pd.Timedelta(days=delay)
            if onset > weather.index.max():
                continue
            last_event_day = day
            records.append(
                {
                    "date": onset,
                    "location_id": loc["location_id"],
                    "state": state.strip(),
                    "county": county.strip(),
                    "lat": loc["lat"],
                    "lon": loc["lon"],
                    "host": "potato" if rng.random() < 0.5 else "tomato",
                    "source": "synthetic_placeholder",
                }
            )

    outbreaks = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["location_id", "date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    logger.warning(
        "Generated %d SYNTHETIC placeholder outbreak events (not real ground truth). "
        "See data/external/SYNTHETIC_DATA_NOTICE.md.",
        len(outbreaks),
    )
    return outbreaks


def write_synthetic_outbreaks(seasons: list[int] | None = None, seed: int | None = None) -> None:
    outbreaks = generate_synthetic_outbreaks(seasons=seasons, seed=seed)
    settings.external_dir.mkdir(parents=True, exist_ok=True)
    outbreaks.to_csv(settings.outbreaks_csv, index=False)
    logger.info("Wrote %d synthetic outbreak rows to %s", len(outbreaks), settings.outbreaks_csv)


if __name__ == "__main__":
    write_synthetic_outbreaks()
