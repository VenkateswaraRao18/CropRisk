import geopandas as gpd
import pandas as pd

from croprisk.viz.outbreak_map import render_outbreak_map_interactive, render_outbreak_map_static
from croprisk.viz.risk_timeline import render_risk_timeline


def test_render_risk_timeline_writes_png(tmp_path) -> None:
    dates = pd.date_range("2023-06-01", periods=10, freq="D")
    predictions = pd.DataFrame(
        {
            "location_id": ["loc_a"] * 10,
            "label": [0] * 8 + [1, 0],
            "risk": [0.1] * 8 + [0.6, 0.3],
            "set_includes_outbreak": [False] * 8 + [True, True],
            "set_includes_no_outbreak": [True] * 10,
        },
        index=dates,
    )
    features = pd.DataFrame(
        {
            "location_id": ["loc_a"] * 10,
            "season": [2023] * 10,
            "favorability_score": [0.2] * 10,
        },
        index=dates,
    )
    outbreaks = pd.DataFrame({"location_id": ["loc_a"], "date": [pd.Timestamp("2023-06-09")]})

    save_path = render_risk_timeline("loc_a", predictions, outbreaks, features, 2023, 0.9, tmp_path)
    assert save_path.exists()
    assert save_path.suffix == ".png"


def test_render_outbreak_map_static_writes_png(tmp_path) -> None:
    gdf = gpd.GeoDataFrame(
        {
            "location_id": ["a", "b"],
            "name": ["Loc A", "Loc B"],
            "lat": [40.0, 42.0],
            "lon": [-75.0, -89.0],
            "predicted_peak_risk": [0.8, 0.1],
            "actual_outbreak_days": [3, 0],
        },
        geometry=gpd.points_from_xy([-75.0, -89.0], [40.0, 42.0]),
        crs="EPSG:4326",
    )
    save_path = render_outbreak_map_static(gdf, tmp_path / "map.png")
    assert save_path.exists()


def test_render_outbreak_map_interactive_writes_html(tmp_path) -> None:
    gdf = gpd.GeoDataFrame(
        {
            "location_id": ["a"],
            "name": ["Loc A"],
            "lat": [40.0],
            "lon": [-75.0],
            "predicted_peak_risk": [0.5],
            "actual_outbreak_days": [1],
        },
        geometry=gpd.points_from_xy([-75.0], [40.0]),
        crs="EPSG:4326",
    )
    save_path = render_outbreak_map_interactive(gdf, tmp_path / "map.html")
    assert save_path.exists()
    assert "leaflet" in save_path.read_text().lower()
