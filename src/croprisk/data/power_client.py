"""NASA POWER daily agroclimatology client with on-disk caching.

One point, one date range -> one cached JSON file -> one tidy DataFrame indexed
by date. POWER uses -999 as its missing-data sentinel; that is converted to
NaN on load so it never reaches downstream features.
"""

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from croprisk.config import settings
from croprisk.logging_config import get_logger

logger = get_logger(__name__)


def _cache_path(lat: float, lon: float, start: date, end: date) -> Path:
    return settings.raw_dir / f"power_{lat:.4f}_{lon:.4f}_{start:%Y%m%d}_{end:%Y%m%d}.json"


def _parse_power_payload(payload: dict) -> pd.DataFrame:
    parameters = payload["properties"]["parameter"]
    df = pd.DataFrame(parameters)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(settings.power_missing_sentinel, np.nan)
    return df.sort_index()


def fetch_power_point(
    lat: float,
    lon: float,
    start: date,
    end: date,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch (or load from cache) daily weather for one point and date range."""
    cache_file = _cache_path(lat, lon, start, end)
    if cache_file.exists():
        logger.debug("Cache hit: %s", cache_file.name)
        payload = json.loads(cache_file.read_text())
        return _parse_power_payload(payload)

    logger.info("Fetching POWER data for (%.4f, %.4f) %s..%s", lat, lon, start, end)
    params = {
        "parameters": ",".join(settings.power_parameters),
        "community": settings.power_community,
        "latitude": lat,
        "longitude": lon,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    http = session or requests
    response = http.get(settings.power_base_url, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload))
    return _parse_power_payload(payload)


def fetch_all_locations(
    locations_csv: Path | None = None,
    seasons: list[int] | None = None,
    season_start_md: tuple[int, int] = (4, 1),
    season_end_md: tuple[int, int] = (10, 31),
) -> dict[str, pd.DataFrame]:
    """Fetch cached weather for every location x growing season in locations.csv."""
    locations_csv = locations_csv or settings.locations_csv
    locations = pd.read_csv(locations_csv)

    if seasons is None:
        outbreaks = pd.read_csv(settings.outbreaks_csv, parse_dates=["date"])
        seasons = sorted(outbreaks["date"].dt.year.unique().tolist())

    results: dict[str, pd.DataFrame] = {}
    session = requests.Session()
    today = date.today()
    for _, loc in locations.iterrows():
        frames = []
        for year in seasons:
            start = date(year, *season_start_md)
            end = min(date(year, *season_end_md), today)
            if start > end:
                continue
            cache_file = _cache_path(loc["lat"], loc["lon"], start, end)
            was_cached = cache_file.exists()
            df = fetch_power_point(loc["lat"], loc["lon"], start, end, session=session)
            frames.append(df)
            if not was_cached:
                time.sleep(settings.power_rate_limit_seconds)
        if frames:
            results[loc["location_id"]] = pd.concat(frames).sort_index()
            results[loc["location_id"]] = results[loc["location_id"]][
                ~results[loc["location_id"]].index.duplicated()
            ]
    logger.info("Fetched weather for %d locations", len(results))
    return results
