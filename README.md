# CropRisk

Weather-driven crop disease risk forecaster. Predicts in-season **late-blight**
(*Phytophthora infestans*) infection risk for potato/tomato from daily
NASA POWER weather, with domain-informed features, time-based validation,
conformal-calibrated uncertainty, and an interactive Streamlit demo.

> **Current status:** the pipeline is fully built and reproducible end to end,
> but the outbreak labels are still **synthetic placeholder data** (real
> weather, fabricated events) pending real USABlight curation — see
> `data/external/SYNTHETIC_DATA_NOTICE.md` and `reports/model_card.md` before
> citing any metric below as ground truth.

## Screenshots

| Risk timeline | Outbreak map |
|---|---|
| ![risk timeline](reports/figures/risk_timeline_lancaster_pa.png) | ![outbreak map](reports/figures/outbreak_map.png) |

## Quickstart

```bash
git clone <this-repo>
cd croprisk
uv sync

# reproduces everything from the committed data/external/*.csv
uv run croprisk fetch      # cache NASA POWER weather for all locations
uv run croprisk build      # join weather x labels, engineer features
uv run croprisk train      # fit baseline + main model artifacts
uv run croprisk evaluate   # time-CV + spatial holdout + conformal coverage
uv run croprisk report     # regenerate risk-timeline + outbreak-map figures

# interactive demo
uv run streamlit run streamlit_app/app.py
```

No API keys required — NASA POWER is a free, unauthenticated API.

## What's implemented

- **Domain-informed features** (`src/croprisk/features/`): growing
  degree-days, estimated leaf-wetness hours, consecutive high-humidity
  spells, and a transparent Smith-period favorability baseline — see
  `weather_features.py` and `favorability.py` for the exact formulas and
  their documented approximations.
- **Time-based validation** (`src/croprisk/models/evaluate.py`):
  `TimeSeriesSplit` CV (never trains on future rows — enforced by
  `tests/test_no_leakage.py`) plus a leave-region-out spatial holdout.
- **Conformal uncertainty** (`src/croprisk/models/conformal.py`): MAPIE
  split-conformal prediction sets, calibrated on a disjoint, chronologically
  earlier season, with reported empirical coverage vs. the 90% target.
- **Models** (`src/croprisk/models/common.py`): favorability-threshold
  baseline (no ML), logistic regression, and LightGBM (falls back to
  `HistGradientBoostingClassifier` if the compiled `lightgbm` extension can't
  load, e.g. missing `libomp` on macOS).
- **Visualizations** (`src/croprisk/viz/`): per-location risk timelines with
  conformal-uncertainty shading, and a peak-season risk map vs. reported
  outbreaks (static PNG + interactive Folium HTML).
- **Streamlit demo** (`streamlit_app/app.py`): outbreak map, risk timeline
  explorer, model-performance dashboard (PR curves, calibration, permutation
  feature importance), all reading from cached processed data.

Full metrics, data-provenance notes, and documented assumptions:
[`reports/model_card.md`](reports/model_card.md).

## Repository layout

See [`CLAUDE.md`](CLAUDE.md) for the full build spec this repo follows.

```
src/croprisk/
├── config.py             # paths, thresholds, GDD base, seed
├── data/                 # NASA POWER client, outbreak labels, dataset join
├── features/             # GDD, leaf wetness, humidity spells, favorability
├── models/                # baselines, LightGBM, CV, conformal, analysis
├── viz/                   # risk timeline, outbreak map
└── cli.py                # croprisk fetch|build|train|evaluate|report
streamlit_app/app.py       # interactive demo
tests/                     # unit tests + critical leakage guards
```

## Deploying the demo (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at `streamlit_app/app.py` on your branch.
3. That's it — `requirements.txt` and the committed
   `data/processed/features.parquet` mean no fetch/build step is needed at
   deploy time.
