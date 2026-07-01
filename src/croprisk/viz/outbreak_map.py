"""County/point map of predicted peak-season risk vs. actual reported
outbreaks -- the "non-technical stakeholder" artifact. Static geopandas/
matplotlib PNG plus an optional interactive folium HTML. Renders from cached
processed data + the conformal test-season predictions, no re-fetching.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

from croprisk.config import settings
from croprisk.logging_config import get_logger

logger = get_logger(__name__)


def compute_location_risk_summary() -> gpd.GeoDataFrame:
    from croprisk.models.conformal import run_conformal

    predictions = run_conformal()["predictions"]
    locations = pd.read_csv(settings.locations_csv)

    risk_summary = (
        predictions.groupby("location_id")
        .agg(
            predicted_peak_risk=("risk", "max"),
            predicted_mean_risk=("risk", "mean"),
            actual_outbreak_days=("label", "sum"),
        )
        .reset_index()
    )
    merged = locations.merge(risk_summary, on="location_id", how="left").fillna(
        {"predicted_peak_risk": 0.0, "predicted_mean_risk": 0.0, "actual_outbreak_days": 0}
    )
    return gpd.GeoDataFrame(
        merged, geometry=gpd.points_from_xy(merged["lon"], merged["lat"]), crs="EPSG:4326"
    )


def render_outbreak_map_static(gdf: gpd.GeoDataFrame, save_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        gdf["lon"],
        gdf["lat"],
        c=gdf["predicted_peak_risk"],
        cmap="Reds",
        s=200,
        edgecolor="black",
        vmin=0,
        vmax=1,
    )
    reported = gdf[gdf["actual_outbreak_days"] > 0]
    if len(reported):
        ax.scatter(
            reported["lon"],
            reported["lat"],
            facecolors="none",
            edgecolors="blue",
            s=420,
            linewidths=2,
            label="Reported outbreak (SYNTHETIC placeholder)",
        )
    for _, row in gdf.iterrows():
        ax.annotate(
            row["location_id"],
            (row["lon"], row["lat"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )
    plt.colorbar(scatter, ax=ax, label="Predicted peak-season risk")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Predicted peak-season late-blight risk vs. reported outbreaks")
    if len(reported):
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def _risk_to_hex(risk: float) -> str:
    r = int(255 * risk)
    g = int(255 * (1 - risk))
    return f"#{r:02x}{g:02x}00"


def render_outbreak_map_interactive(gdf: gpd.GeoDataFrame, save_path: Path) -> Path:
    import folium

    center = [gdf["lat"].mean(), gdf["lon"].mean()]
    fmap = folium.Map(location=center, zoom_start=4, tiles="cartodbpositron")
    for _, row in gdf.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=10 + 10 * row["predicted_peak_risk"],
            color="blue"
            if row["actual_outbreak_days"] > 0
            else _risk_to_hex(row["predicted_peak_risk"]),
            fill=True,
            fill_color=_risk_to_hex(row["predicted_peak_risk"]),
            fill_opacity=0.8,
            popup=(
                f"{row['name']}<br>Peak risk: {row['predicted_peak_risk']:.2f}<br>"
                f"Reported outbreak-days (test season): {int(row['actual_outbreak_days'])}"
            ),
        ).add_to(fmap)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(save_path))
    return save_path


def render_outbreak_map() -> dict:
    gdf = compute_location_risk_summary()
    static_path = render_outbreak_map_static(gdf, settings.figures_dir / "outbreak_map.png")
    interactive_path = render_outbreak_map_interactive(
        gdf, settings.figures_dir / "outbreak_map.html"
    )
    logger.info("Wrote outbreak map: %s, %s", static_path, interactive_path)
    return {"static": static_path, "interactive": interactive_path}


if __name__ == "__main__":
    render_outbreak_map()
