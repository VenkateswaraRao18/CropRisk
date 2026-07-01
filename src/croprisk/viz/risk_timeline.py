"""Per-location risk timeline: predicted daily risk vs. the favorability
baseline, with conformal-set ambiguity shaded and actual outbreak dates
marked. Renders from cached processed data + the conformal test-season
predictions -- no re-fetching.

Conformal sets from MAPIE classification are discrete (a subset of
{no-outbreak, outbreak}), not a continuous interval, so rather than
fabricate a continuous +/- band we shade days where the set is ambiguous
(includes both classes) -- that is the visual analogue of "the model isn't
confident here" for a classification conformal set.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from croprisk.config import settings
from croprisk.logging_config import get_logger

logger = get_logger(__name__)


def render_risk_timeline(
    location_id: str,
    predictions: pd.DataFrame,
    outbreaks: pd.DataFrame,
    features: pd.DataFrame,
    test_season: int,
    target_coverage: float,
    save_dir: Path,
) -> Path:
    loc_pred = predictions[predictions["location_id"] == location_id].sort_index()
    loc_features = features[
        (features["location_id"] == location_id) & (features["season"] == test_season)
    ].sort_index()
    loc_outbreaks = outbreaks[
        (outbreaks["location_id"] == location_id) & (outbreaks["date"].dt.year == test_season)
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(loc_pred.index, loc_pred["risk"], label="Predicted risk (main model)", color="crimson")
    ax.plot(
        loc_features.index,
        loc_features["favorability_score"],
        label="Favorability baseline (no ML)",
        color="gray",
        linestyle="--",
    )

    ambiguous = loc_pred["set_includes_outbreak"] & loc_pred["set_includes_no_outbreak"]
    ax.fill_between(
        loc_pred.index,
        0,
        1,
        where=ambiguous.to_numpy(),
        color="orange",
        alpha=0.15,
        step="mid",
        label=f"{target_coverage:.0%} conformal set ambiguous",
    )

    for d in loc_outbreaks["date"]:
        ax.axvline(d, color="black", linestyle=":", alpha=0.6)
    if len(loc_outbreaks):
        ax.scatter(
            loc_outbreaks["date"],
            [1.02] * len(loc_outbreaks),
            marker="v",
            color="black",
            clip_on=False,
            label="Reported outbreak (SYNTHETIC placeholder)",
            zorder=5,
        )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Risk")
    ax.set_xlabel("Date")
    ax.set_title(f"Late-blight risk timeline -- {location_id} ({test_season})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"risk_timeline_{location_id}.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def render_all_risk_timelines(
    locations: list[str] | None = None, max_locations: int = 4
) -> list[Path]:
    from croprisk.data.outbreaks import load_outbreaks
    from croprisk.models.conformal import run_conformal

    result = run_conformal()
    predictions = result["predictions"]
    summary = result["summary"]
    outbreaks = load_outbreaks()
    features = pd.read_parquet(settings.features_parquet)

    if locations is None:
        with_outbreaks = predictions.loc[predictions["label"] == 1, "location_id"].unique().tolist()
        locations = (
            with_outbreaks[:max_locations]
            or predictions["location_id"].unique().tolist()[:max_locations]
        )

    paths = [
        render_risk_timeline(
            loc,
            predictions,
            outbreaks,
            features,
            summary["test_season"],
            summary["target_coverage"],
            settings.figures_dir,
        )
        for loc in locations
    ]
    logger.info("Wrote %d risk timeline figures to %s", len(paths), settings.figures_dir)
    return paths


if __name__ == "__main__":
    render_all_risk_timelines()
