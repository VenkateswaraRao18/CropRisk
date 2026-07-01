# CLAUDE.md — CropRisk

> Weather-driven crop disease risk forecaster. Predicts in-season **late-blight**
> (*Phytophthora infestans*) infection risk for potato/tomato from daily weather,
> validated against real outbreak reports.

This file is the source of truth for how this project is built. Read it fully
before writing code. When something here conflicts with a quick instinct, follow
this file. Keep this file updated as decisions change.

---

## 1. Why this project exists

This is a portfolio project whose scope is fixed by a resume bullet. **Every claim
below must end up true and demonstrable in the repo**, or the bullet must change.
Do not add scope that isn't here; do not drop scope that is.

The resume claims, verbatim, that CropRisk:
1. is a **time-series ML pipeline** forecasting late-blight infection risk from **daily weather** (temperature, humidity, precipitation);
2. uses **domain-informed features**: **growing degree-days**, **estimated leaf-wetness hours**, and **consecutive high-humidity spells**;
3. is validated with **time-based cross-validation (no future leakage)**;
4. produces **conformal-calibrated risk intervals** for **uncertainty estimation**;
5. is **benchmarked against real USABlight outbreak reports**;
6. ships **per-location risk-timeline** and **outbreak-map** visualizations for technical and non-technical stakeholders.

If a milestone in §9 is cut, update the resume bullet to match. Truthfulness of the
bullet is a hard requirement.

---

## 2. Tech stack & conventions

- **Python 3.11+**, managed with `uv` (preferred) or `venv` + `pip`.
- Core libs: `pandas`, `numpy`, `scikit-learn`, `requests`.
- Modeling extras: `lightgbm` (or fall back to `sklearn.ensemble.HistGradientBoostingClassifier` if install is a problem).
- Uncertainty: `mapie` (conformal prediction).
- Geospatial/viz: `matplotlib`, `plotly`, `geopandas` (+ `pyogrio`), optional `folium`.
- Quality: `ruff` (lint+format), `pytest`, type hints everywhere, `pydantic` for config.

Conventions:
- Type-hint all public functions. Docstrings on modules and non-trivial functions.
- Pure functions for feature logic (input DataFrame → output DataFrame); no hidden state.
- Set `random_state=42` everywhere randomness appears. Expose it via config, don't hardcode inline.
- Structured logging via the stdlib `logging` module, not `print`.
- **Cache every network pull to disk** under `data/raw/`; never re-hit an API for data already fetched. Fetch functions check cache first.
- Run `ruff check . && ruff format . && pytest -q` before considering any milestone done.

---

## 3. Repository layout

Create this structure. Keep modules small and single-purpose.

```
croprisk/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── data/
│   ├── raw/              # cached NASA POWER JSON, raw outbreak dumps (gitignored)
│   ├── external/         # hand-curated outbreak reports CSV (COMMITTED — it's small & precious)
│   ├── interim/          # joined but unfeatured
│   └── processed/        # model-ready parquet
├── src/croprisk/
│   ├── __init__.py
│   ├── config.py         # pydantic settings: paths, thresholds, GDD base, seed
│   ├── data/
│   │   ├── power_client.py    # NASA POWER fetch + cache
│   │   ├── outbreaks.py       # load/clean outbreak labels
│   │   └── build_dataset.py   # join weather × location-days × labels
│   ├── features/
│   │   ├── weather_features.py  # GDD, leaf wetness, humidity spells, lags/rolls
│   │   └── favorability.py      # Smith-period / severity baseline (heuristic to beat)
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py          # metrics + time-CV + spatial holdout
│   │   └── conformal.py         # MAPIE wrappers
│   ├── viz/
│   │   ├── risk_timeline.py
│   │   └── outbreak_map.py
│   └── cli.py            # `croprisk fetch|build|train|evaluate|report`
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   └── 03_modeling.ipynb
├── reports/
│   ├── figures/
│   └── model_card.md
└── tests/
    ├── test_features.py
    ├── test_power_client.py
    └── test_no_leakage.py   # critical — see §7
```

---

## 4. Data sources

### 4.1 Weather — NASA POWER (primary, free, no API key)

Daily agroclimatology point API. No auth. Endpoint pattern:

```
https://power.larc.nasa.gov/api/temporal/daily/point
  ?parameters=T2M,T2M_MAX,T2M_MIN,T2MDEW,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN
  &community=AG
  &latitude={lat}&longitude={lon}
  &start={YYYYMMDD}&end={YYYYMMDD}
  &format=JSON
```

Parameter meanings to rely on:
- `T2M`, `T2M_MAX`, `T2M_MIN` — 2 m air temperature (°C), daily mean/max/min.
- `T2MDEW` — 2 m dew point (°C). Used to estimate leaf wetness.
- `RH2M` — 2 m relative humidity (%).
- `PRECTOTCORR` — corrected precipitation (mm/day).
- `ALLSKY_SFC_SW_DWN` — solar radiation.

`power_client.py` requirements:
- One function fetches one point for one date range, caches JSON to
  `data/raw/power_{lat}_{lon}_{start}_{end}.json`, returns a tidy DataFrame
  indexed by date with float columns. POWER uses `-999` as its fill/missing
  sentinel — convert those to `NaN` on load, never let `-999` reach a feature.
- Batch helper loops over a locations table (see §4.3) with polite rate limiting
  (sleep ~1 s between calls) and resumes from cache.

### 4.2 Labels — real outbreak reports (the honest hard part)

**USABlight** (usablight.org) publishes confirmed late-blight occurrences with
county + date + host + genotype. There is no clean public API. Handle it in this
order, and **document which path was used in `reports/model_card.md`**:

1. **Preferred:** hand-curate a CSV of confirmed occurrences (date, state, county,
   lat, lon, host) from USABlight's historical occurrence pages and cooperative-
   extension bulletins. Even 80–250 real positive events across several seasons is
   enough for a credible portfolio result. Commit it to `data/external/outbreaks.csv`.
   This is real ground truth and satisfies claim #5 — treat it as the project's crown jewels.
2. **Densify negatives:** for each outbreak location, pull a window of surrounding
   location-days with no report and label them 0. Be explicit that "no report" is
   a *proxy* for "no outbreak" (reporting is incomplete) — this is a modeling
   assumption to document, not to hide.
3. **Secondary check, never the primary label:** a favorability heuristic
   (§4.4 / `favorability.py`) can generate weak labels to sanity-check coverage,
   but the reported metrics that go on the resume must be against the **real**
   curated outbreaks, not the heuristic.

Do **not** invent outbreak data. If curation stalls, reduce geographic/temporal
scope (e.g., one region, three seasons) rather than fabricate. Fewer real labels
beats many fake ones.

### 4.3 Locations table

`data/external/locations.csv` with `location_id, name, lat, lon, region`. Derive it
from the counties present in the outbreak CSV plus a set of matched control
counties. This drives the weather fetch.

### 4.4 Favorability baseline (the thing the ML must beat)

Implement a transparent agronomic heuristic so the model has a non-trivial
baseline. Late blight favors ~10–24 °C with prolonged high humidity / leaf wetness.
Approximate a **Smith period**: two consecutive days each with min temp ≥ 10 °C and
≥ 11 h of RH ≥ 90 %. POWER is daily, so estimate "hours RH ≥ 90 %" from daily `RH2M`
and dew-point depression (see §5) — state this approximation clearly. Output a daily
`favorability_score` and a boolean `smith_period`. Report how the ML model compares
to simply thresholding this score.

---

## 5. Feature engineering (`weather_features.py`)

All three named resume features are **required** and must be unit-tested. Input is a
per-location daily weather DataFrame sorted by date; output adds feature columns.
**Every accumulating/rolling feature must reset per location and per growing season**
(default season = calendar year unless configured) to prevent cross-season leakage.

Required features:

1. **Growing degree-days (GDD).** `gdd_day = max(0, (T2M_MAX + T2M_MIN)/2 - T_base)`
   with `T_base` configurable (default 7 °C; expose it). Provide daily GDD and a
   season-cumulative `gdd_cum`. Reset accumulation at season boundaries.

2. **Estimated leaf-wetness hours.** Daily data lacks true wetness duration, so
   estimate it and label it an estimate. Reasonable proxy: hours where RH ≥ 90 %,
   approximated from `RH2M` and dew-point depression `(T2M - T2MDEW)` — small
   depression + high RH ⇒ more wetness hours; add precipitation days as wet.
   Implement one documented formula, keep it in a single function, and note the
   assumption in the model card.

3. **Consecutive high-humidity spells.** Running count of consecutive days with
   `RH2M ≥ threshold` (default 90 %), plus `spell_max_last_14d`. Resets when a day
   breaks the streak.

Plus supporting temporal features (all backward-looking only):
- Rolling windows over 3/5/7/10/14 days for temp mean, RH mean, precip sum,
  leaf-wetness sum, favorable-temp-day count (days with 10 ≤ T2M ≤ 24).
- Lagged single-day values (t-1, t-3, t-7).
- The `favorability_score` and `smith_period` from §4.4 as features.

**Leakage rule for features:** a feature computed for prediction date *d* may use
weather from *d* and earlier only. No centered/forward windows. `test_no_leakage.py`
must assert this by checking that shifting future weather does not change any
feature value at date *d*.

---

## 6. Modeling (`models/`)

Two deliverable framings — build the **classification** track first; the regression
track is an optional stretch.

**Classification (primary):** binary target = outbreak within a forecast horizon
(default: outbreak reported at this location within the next 7 days). Models:
- Baseline A: threshold on `favorability_score` (no ML).
- Baseline B: `LogisticRegression` on scaled features.
- Main: `LightGBM` (or `HistGradientBoostingClassifier`).
Handle class imbalance with `class_weight`/`scale_pos_weight`; **optimize and report
for precision–recall, not accuracy** (positives are rare). Calibrate probabilities
(`CalibratedClassifierCV` or inspect a calibration curve) so predicted "risk" is a
real probability.

**Regression (optional stretch):** predict a continuous next-7-day favorability/risk
score; pairs naturally with conformal intervals for a "risk ± band" story.

Report these metrics (in `evaluate.py`): PR-AUC (primary), ROC-AUC, Brier score
(calibration), precision & recall at the chosen operating threshold, and precision@k
for the top-k highest-risk location-days. Always show the ML model **vs. the
favorability baseline** — beating it is the headline result.

---

## 7. Validation & leakage (`evaluate.py`, `tests/test_no_leakage.py`)

This is the part reviewers probe, so make it airtight.

- **Time-based CV:** `sklearn.model_selection.TimeSeriesSplit` over chronologically
  ordered data. Never a random shuffle split. Report mean ± std across folds.
- **Spatial holdout (robustness):** also evaluate leave-region-out (train on some
  regions, test on unseen ones). Discuss the gap between temporal and spatial
  generalization in the model card — this is a strong talking point.
- **No future leakage, enforced three ways:** (1) feature windows are backward-only
  (§5); (2) any scaler/encoder is `fit` on train folds only, inside a `Pipeline`;
  (3) `test_no_leakage.py` asserts feature stability under future perturbation and
  that no fold uses future rows for training.
- **Seasonal boundaries:** ensure a single growing season isn't split such that
  early-season rows train and late-season rows of the *same* season test in a way
  that leaks accumulation. Prefer whole-season blocks in CV where feasible.

---

## 8. Uncertainty — conformal intervals (`models/conformal.py`)

Use **MAPIE** to produce calibrated uncertainty; this satisfies claim #4.
- Classification: `MapieClassifier` to produce prediction *sets* / calibrated risk
  at a target coverage (e.g., 90 %). Report empirical coverage on a held-out
  calibration split to show the guarantee holds.
- Regression track: `MapieRegressor` (e.g., jackknife+ or CV+) to output a risk
  point estimate with a conformal interval.
- The calibration set must be disjoint from train and test, and respect time order
  (calibrate on a period before the test period). Plot predicted risk with its
  conformal band in the timeline viz (§9).

State the achieved coverage vs. target in the model card. "90 % conformal intervals
with 89–91 % empirical coverage" is the kind of concrete line that makes the resume
bullet credible in an interview.

---

## 9. Visualizations (`viz/`) — required deliverables

1. **Per-location risk timeline** (`risk_timeline.py`): x = date over a season,
   y = predicted daily risk, with the conformal band shaded, actual outbreak dates
   marked, and the favorability baseline overlaid for contrast. One figure per
   selected location, saved to `reports/figures/`.
2. **Outbreak map** (`outbreak_map.py`): county/point map of predicted peak-season
   risk vs. actual reported outbreaks (color = predicted risk, markers = real
   reports). `geopandas` static version + optional `folium`/`plotly` interactive
   HTML. This is the "non-technical stakeholder" artifact — make it legible without
   ML background.

Both must render from cached processed data via the CLI without re-fetching.

---

## 10. CLI (`cli.py`)

Expose the pipeline as subcommands so the whole thing is reproducible end to end:
```
croprisk fetch      # pull + cache NASA POWER for all locations
croprisk build      # join weather × labels, engineer features → data/processed/
croprisk train      # fit models, save artifacts
croprisk evaluate   # time-CV + spatial holdout + conformal coverage → metrics
croprisk report     # regenerate all figures + model_card.md
```
`fetch → build → train → evaluate → report` run in order should reproduce everything
from scratch (given the committed `data/external/*.csv`).

---

## 11. Build order (milestones)

Do these in sequence; each ends green (`ruff` + `pytest` pass) before the next.

- **M0 — Scaffold.** Repo layout, `pyproject.toml`, config, logging, ruff, empty tests. `croprisk --help` works.
- **M1 — Weather.** `power_client.py` + cache + `-999`→NaN handling + a real fetch for a few locations. Test with a tiny recorded fixture.
- **M2 — Labels.** Curate `data/external/outbreaks.csv` (real reports), build `locations.csv`, `outbreaks.py` loads/validates them.
- **M3 — Dataset.** `build_dataset.py` joins weather × location-days, attaches labels + forecast horizon → `data/interim/`.
- **M4 — Features.** GDD, leaf-wetness, humidity spells, rollings, favorability. Unit tests incl. **`test_no_leakage.py`**. → `data/processed/`.
- **M5 — Models + CV.** Baselines + LightGBM, TimeSeriesSplit, spatial holdout, PR-focused metrics, beat the favorability baseline.
- **M6 — Conformal.** MAPIE intervals + empirical coverage check.
- **M7 — Viz + report.** Risk timeline, outbreak map, `model_card.md`, README with results.
- **M8 — Polish.** README quickstart, reproducibility check (fresh clone → `fetch…report`), screenshots in README, tag a release. Matches the PyPI-grade polish of the existing DocuWeave repo.

---

## 12. Definition of done (maps 1:1 to the resume bullet)

- [x] Daily-weather → risk pipeline runs end-to-end from the CLI. *(claim 1)*
- [x] GDD, estimated leaf-wetness hours, and consecutive-humidity-spell features exist and are tested. *(claim 2)*
- [x] `TimeSeriesSplit` used; `test_no_leakage.py` passes; spatial holdout reported. *(claim 3)*
- [x] MAPIE conformal intervals with reported empirical coverage (88.9% vs. 90% target). *(claim 4)*
- [ ] Metrics computed against **real** curated USABlight-derived outbreaks; ML beats the favorability baseline. *(claim 5 — NOT YET TRUE: `data/external/outbreaks.csv` is still synthetic placeholder data, see `data/external/SYNTHETIC_DATA_NOTICE.md`. On the synthetic set, logistic regression beats both the baseline and LightGBM on PR-AUC; LightGBM has the best calibration. Re-run `croprisk evaluate` once real labels land.)*
- [x] Risk-timeline and outbreak-map figures committed to `reports/figures/`. *(claim 6)*
- [x] `model_card.md` documents data sources, the leaf-wetness/Smith-period approximations, the "no report = negative" assumption, and headline metrics.
- [x] README quickstart reproduces results from a clean clone (verified via a fresh `git clone` + `uv sync` + full `fetch→build→train→evaluate→report` run).
- [x] Streamlit demo (`streamlit_app/app.py`) deployed-ready: committed `data/processed/features.parquet`, `requirements.txt`, `.streamlit/config.toml`.

**Only remaining gap before the resume bullet is fully true: replace the
synthetic outbreak labels with real hand-curated USABlight data (section
4.2) and re-run `croprisk evaluate`/`report`.**

---

## 13. Honesty guardrails

- Never fabricate outbreak data, weather data, or metrics. If data is thin, shrink
  scope and say so in the model card.
- Label every estimate an estimate (leaf wetness, hourly RH from daily data,
  "no report" negatives). Documenting these assumptions is itself a graded
  deliverable per the job description, not a weakness.
- The number that goes on the resume is the one from real-label evaluation. If it's
  modest, report it honestly — a defensible modest result beats an inflated one you
  can't explain in an interview.
