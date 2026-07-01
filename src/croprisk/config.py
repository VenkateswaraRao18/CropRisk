"""Central configuration for CropRisk: paths, thresholds, and the global seed."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CROPRISK_", env_file=".env", extra="ignore")

    random_state: int = 42

    # --- paths ---
    data_dir: Path = REPO_ROOT / "data"
    raw_dir: Path = REPO_ROOT / "data" / "raw"
    external_dir: Path = REPO_ROOT / "data" / "external"
    interim_dir: Path = REPO_ROOT / "data" / "interim"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    reports_dir: Path = REPO_ROOT / "reports"
    figures_dir: Path = REPO_ROOT / "reports" / "figures"
    models_dir: Path = REPO_ROOT / "models"

    outbreaks_csv: Path = REPO_ROOT / "data" / "external" / "outbreaks.csv"
    locations_csv: Path = REPO_ROOT / "data" / "external" / "locations.csv"
    dataset_parquet: Path = REPO_ROOT / "data" / "interim" / "dataset.parquet"
    features_parquet: Path = REPO_ROOT / "data" / "processed" / "features.parquet"

    # --- NASA POWER ---
    power_base_url: str = "https://power.larc.nasa.gov/api/temporal/daily/point"
    power_parameters: list[str] = Field(
        default_factory=lambda: [
            "T2M",
            "T2M_MAX",
            "T2M_MIN",
            "T2MDEW",
            "RH2M",
            "PRECTOTCORR",
            "ALLSKY_SFC_SW_DWN",
        ]
    )
    power_community: str = "AG"
    power_missing_sentinel: float = -999.0
    power_rate_limit_seconds: float = 1.0

    # --- domain thresholds ---
    gdd_base_temp_c: float = 7.0
    high_humidity_threshold_pct: float = 90.0
    smith_period_min_temp_c: float = 10.0
    smith_period_min_rh_hours: float = 11.0
    favorable_temp_low_c: float = 10.0
    favorable_temp_high_c: float = 24.0

    # --- labeling / forecasting ---
    forecast_horizon_days: int = 7
    negative_window_days: int = 21

    # --- rolling windows used across feature functions ---
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 5, 7, 10, 14])
    lag_days: list[int] = Field(default_factory=lambda: [1, 3, 7])

    # --- conformal ---
    conformal_target_coverage: float = 0.9


settings = Settings()
