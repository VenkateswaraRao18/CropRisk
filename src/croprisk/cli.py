"""CropRisk CLI: fetch | build | train | evaluate | report.

Running the five subcommands in order reproduces the full pipeline from the
committed `data/external/*.csv` files.
"""

import click

from croprisk.logging_config import get_logger

logger = get_logger(__name__)


@click.group()
def app() -> None:
    """CropRisk: weather-driven late-blight risk forecasting pipeline."""


@app.command()
def fetch() -> None:
    """Pull and cache NASA POWER weather for all locations in locations.csv."""
    from croprisk.data.power_client import fetch_all_locations

    fetch_all_locations()


@app.command()
def build() -> None:
    """Join weather x location-days x labels and engineer features."""
    from croprisk.data.build_dataset import build_dataset
    from croprisk.features.weather_features import build_features

    dataset = build_dataset()
    build_features(dataset)


@app.command()
def train() -> None:
    """Fit baseline and main models, save artifacts."""
    from croprisk.models.train import train_models

    train_models()


@app.command()
def evaluate() -> None:
    """Run time-CV + spatial holdout + conformal coverage, report metrics."""
    from croprisk.models.evaluate import run_evaluation

    run_evaluation()


@app.command()
def report() -> None:
    """Regenerate all figures and the model card from cached processed data."""
    from croprisk.viz.outbreak_map import render_outbreak_map
    from croprisk.viz.risk_timeline import render_all_risk_timelines

    render_all_risk_timelines()
    render_outbreak_map()


if __name__ == "__main__":
    app()
