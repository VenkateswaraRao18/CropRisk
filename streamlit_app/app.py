"""CropRisk demo: an interactive, recruiter-shareable window onto the same
cached processed data and conformal predictions used by `croprisk report`.
No re-fetching, no re-training on every interaction (results are cached).
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from croprisk.config import settings
from croprisk.data.outbreaks import load_outbreaks
from croprisk.models.analysis import (
    compute_calibration_curve,
    compute_feature_importance,
    compute_pr_curves,
)
from croprisk.models.conformal import run_conformal

st.set_page_config(page_title="CropRisk", layout="wide", page_icon="\U0001f96c")

PRIMARY = "#1b7a3d"
ACCENT = "#c1440e"
MODEL_LABELS = {
    "favorability_baseline": "Favorability baseline (no ML)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "Main model (LightGBM)",
}
MODEL_COLORS = {
    "favorability_baseline": "#9aa0a6",
    "logistic_regression": "#3b7dd8",
    "lightgbm": ACCENT,
}

st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px; }}
    h1, h2, h3 {{ font-family: 'Helvetica Neue', sans-serif; }}
    h1 {{ color: {PRIMARY}; font-weight: 700; }}
    div[data-testid="stMetric"] {{
        background: #f7f9f7;
        border: 1px solid #e3e8e3;
        border-radius: 10px;
        padding: 14px 16px 8px 16px;
    }}
    div[data-testid="stMetric"] label,
    div[data-testid="stMetricLabel"] * {{ font-weight: 600 !important; color: #444 !important; }}
    div[data-testid="stMetricValue"] * {{ color: #14361f !important; }}
    .stTabs [data-baseweb="tab"] {{ font-size: 15px; font-weight: 600; }}
    .crop-subtitle {{ color: #5a5a5a; font-size: 1.05rem; margin-top: -0.6rem; }}
    .crop-footnote {{ color: #9a9a9a; font-size: 0.8rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Fitting model and running conformal calibration...")
def get_conformal_result() -> tuple[dict, pd.DataFrame]:
    result = run_conformal()
    return result["summary"], result["predictions"]


@st.cache_data
def get_features() -> pd.DataFrame:
    return pd.read_parquet(settings.features_parquet)


@st.cache_data
def get_outbreaks() -> pd.DataFrame:
    return load_outbreaks()


@st.cache_data
def get_metrics() -> dict:
    return json.loads((settings.reports_dir / "metrics.json").read_text())


@st.cache_data
def get_locations() -> pd.DataFrame:
    return pd.read_csv(settings.locations_csv)


@st.cache_data(show_spinner="Computing precision-recall curves...")
def get_pr_curves() -> dict:
    return compute_pr_curves()


@st.cache_data(show_spinner="Computing calibration curve...")
def get_calibration_curve() -> dict:
    return compute_calibration_curve()


@st.cache_data(show_spinner="Computing feature importance (permutation, ~10-20s)...")
def get_feature_importance() -> pd.DataFrame:
    return compute_feature_importance()


summary, predictions = get_conformal_result()
features = get_features()
outbreaks = get_outbreaks()
metrics = get_metrics()
locations = get_locations()

st.title("\U0001f96c CropRisk")
st.markdown(
    '<p class="crop-subtitle">Weather-driven late-blight infection-risk forecasting for '
    "potato/tomato — domain-informed features, time-based validation, and "
    "conformal-calibrated uncertainty.</p>",
    unsafe_allow_html=True,
)

best_name, best_cv = max(metrics["time_cv"].items(), key=lambda kv: kv[1]["pr_auc_mean"])
baseline_pr_auc = metrics["time_cv"]["favorability_baseline"]["pr_auc_mean"]
uplift = (best_cv["pr_auc_mean"] / baseline_pr_auc - 1) * 100 if baseline_pr_auc else 0.0

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    f"Best model PR-AUC ({MODEL_LABELS[best_name]})",
    f"{best_cv['pr_auc_mean']:.3f}",
    f"{uplift:+.0f}% vs. baseline",
)
kpi2.metric("ROC-AUC", f"{best_cv['roc_auc_mean']:.3f}")
c = metrics["conformal"]
kpi3.metric(
    "Conformal coverage", f"{c['empirical_coverage']:.1%}", f"target {c['target_coverage']:.0%}"
)
kpi4.metric("Location-days modeled", f"{len(features):,}", f"{len(locations)} locations")

st.divider()

tab_overview, tab_timeline, tab_performance, tab_about = st.tabs(
    [
        "\U0001f5fa️ Outbreak Map",
        "\U0001f4c8 Risk Timeline",
        "\U0001f4ca Model Performance",
        "ℹ️ About",
    ]
)

with tab_overview:
    st.subheader(f"Predicted peak-season risk ({summary['test_season']}) vs. reported outbreaks")
    risk_summary = (
        predictions.groupby("location_id")
        .agg(predicted_peak_risk=("risk", "max"), actual_outbreak_days=("label", "sum"))
        .reset_index()
    )
    merged = locations.merge(risk_summary, on="location_id", how="left").fillna(
        {"predicted_peak_risk": 0.0, "actual_outbreak_days": 0}
    )
    fig_map = px.scatter_geo(
        merged,
        lat="lat",
        lon="lon",
        color="predicted_peak_risk",
        scope="usa",
        color_continuous_scale="Reds",
        range_color=(0, 1),
        hover_name="name",
        hover_data={
            "predicted_peak_risk": ":.2f",
            "actual_outbreak_days": True,
            "lat": False,
            "lon": False,
        },
    )
    fig_map.update_traces(marker=dict(size=20, line=dict(width=2, color="#2f2f2f")))
    fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=480)
    st.plotly_chart(fig_map, use_container_width=True)
    st.caption("Marker color = predicted peak-season risk. Hover a point for details.")

with tab_timeline:
    location_ids = sorted(predictions["location_id"].unique())
    selected = st.selectbox("Location", location_ids)

    loc_pred = predictions[predictions["location_id"] == selected].sort_index()
    loc_features = features[
        (features["location_id"] == selected) & (features["season"] == summary["test_season"])
    ].sort_index()
    loc_outbreaks = outbreaks[
        (outbreaks["location_id"] == selected)
        & (outbreaks["date"].dt.year == summary["test_season"])
    ]

    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=loc_pred.index,
            y=loc_pred["risk"],
            name="Predicted risk (main model)",
            line=dict(color=ACCENT, width=2.5),
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=loc_features.index,
            y=loc_features["favorability_score"],
            name="Favorability baseline",
            line=dict(color="#9aa0a6", dash="dash"),
        )
    )
    for d in loc_outbreaks["date"]:
        fig_line.add_vline(x=d, line_dash="dot", line_color="#2f2f2f", opacity=0.5)
    if len(loc_outbreaks):
        fig_line.add_trace(
            go.Scatter(
                x=loc_outbreaks["date"],
                y=[1.03] * len(loc_outbreaks),
                mode="markers",
                marker=dict(symbol="triangle-down", color="#2f2f2f", size=11),
                name="Reported outbreak",
            )
        )
    fig_line.update_layout(
        yaxis_range=[0, 1.1],
        yaxis_title="Risk",
        xaxis_title="Date",
        title=f"Late-blight risk timeline — {selected} ({summary['test_season']})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60),
        height=460,
    )
    st.plotly_chart(fig_line, use_container_width=True)

with tab_performance:
    st.subheader("Precision vs. recall — main model vs. baselines")
    pr_curves = get_pr_curves()
    fig_pr = go.Figure()
    for name, curve in pr_curves.items():
        fig_pr.add_trace(
            go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                name=MODEL_LABELS[name],
                line=dict(color=MODEL_COLORS[name], width=2.5),
            )
        )
    fig_pr.update_layout(
        xaxis_title="Recall", yaxis_title="Precision", height=420, margin=dict(t=20)
    )
    st.plotly_chart(fig_pr, use_container_width=True)

    col_cal, col_imp = st.columns(2)
    with col_cal:
        st.subheader("Calibration (main model)")
        cal = get_calibration_curve()
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], name="Perfect calibration", line=dict(color="#ccc", dash="dot")
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=cal["prob_pred"],
                y=cal["prob_true"],
                name="Main model",
                mode="lines+markers",
                line=dict(color=ACCENT),
            )
        )
        fig_cal.update_layout(
            xaxis_title="Mean predicted risk",
            yaxis_title="Observed outbreak rate",
            height=380,
            margin=dict(t=20),
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    with col_imp:
        st.subheader("Top drivers (permutation importance)")
        importance_df = get_feature_importance().head(12).iloc[::-1]
        fig_imp = go.Figure(
            go.Bar(
                x=importance_df["importance_mean"],
                y=importance_df["feature"],
                orientation="h",
                marker_color=PRIMARY,
                error_x=dict(type="data", array=importance_df["importance_std"]),
            )
        )
        fig_imp.update_layout(
            xaxis_title="Δ PR-AUC when shuffled", height=380, margin=dict(t=20, l=10)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Time-series CV (chronological, 5-fold, never trains on future rows)")
    cv_rows = [
        {
            "model": MODEL_LABELS[name],
            "PR-AUC": f"{cv['pr_auc_mean']:.3f} ± {cv['pr_auc_std']:.3f}",
            "ROC-AUC": f"{cv['roc_auc_mean']:.3f}",
            "Brier score": f"{cv['brier_score_mean']:.3f}",
        }
        for name, cv in metrics["time_cv"].items()
    ]
    st.table(pd.DataFrame(cv_rows).set_index("model"))

    st.subheader("Spatial holdout (leave-region-out)")
    spatial_rows = [
        {
            "model": MODEL_LABELS[name],
            "PR-AUC mean": f"{sh['pr_auc_mean']:.3f}",
            "PR-AUC std": f"{sh['pr_auc_std']:.3f}",
        }
        for name, sh in metrics["spatial_holdout"].items()
    ]
    st.table(pd.DataFrame(spatial_rows).set_index("model"))

    st.caption(
        f"Conformal: train={c['train_season']}, calibrate={c['calib_season']}, "
        f"test={c['test_season']} — three disjoint, chronologically ordered season blocks."
    )

with tab_about:
    model_card_path = Path(settings.reports_dir) / "model_card.md"
    st.markdown(model_card_path.read_text())

st.markdown(
    '<p class="crop-footnote">Demo build trained on synthetic placeholder outbreak labels '
    "derived from real NASA POWER weather — see the About tab for full data-provenance "
    "notes.</p>",
    unsafe_allow_html=True,
)
