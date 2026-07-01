# CropRisk model card

Weather-driven late-blight (*Phytophthora infestans*) infection-risk forecaster
for potato/tomato. This card documents data sources, key approximations, and
headline metrics for the current state of the repo.

## STATUS: labels are currently SYNTHETIC placeholder data

**The outbreak labels used for every metric in this document are synthetic
placeholders, not real USABlight reports.** See
`data/external/SYNTHETIC_DATA_NOTICE.md`. They were generated from real,
cached NASA POWER weather via the favorability heuristic below plus a random
regional-susceptibility multiplier and incubation delay, so they correlate
with weather the way real blight would -- enough to exercise every stage of
the pipeline end to end -- but they are **not observed ground truth**. The
resume claim ("benchmarked against real USABlight outbreak reports") is not
yet true; it becomes true once `data/external/outbreaks.csv` is replaced with
hand-curated real occurrences (CLAUDE.md sections 4.2, 13).

## Data sources

- **Weather**: NASA POWER daily agroclimatology point API (`T2M`, `T2M_MAX`,
  `T2M_MIN`, `T2MDEW`, `RH2M`, `PRECTOTCORR`, `ALLSKY_SFC_SW_DWN`), real data,
  cached to `data/raw/`. 8 locations x growing seasons 2021-2023
  (Apr 1 - Oct 31), 5,136 location-days total.
- **Locations**: 8 real potato/tomato-growing counties spanning 8 climate
  regions (`data/external/locations.csv`), chosen to give the spatial holdout
  a mix of humid/temperate (higher blight susceptibility) and arid/hot
  regions (lower susceptibility, e.g. `pacific_northwest_arid`, one region
  with genuinely 0 synthetic events).
- **Labels**: SYNTHETIC placeholder, see above. Real curation path is
  documented in CLAUDE.md section 4.2.

## Approximations (documented, not hidden)

- **Estimated leaf-wetness hours** (`weather_features.estimate_leaf_wetness_hours`):
  NASA POWER has no wetness-duration sensor. Hours are estimated from an RH
  ramp (0h at RH2M<=70%, capped at 16h at RH2M>=100%) damped by dew-point
  depression (T2M - T2MDEW), plus a flat +4h on any day with measurable
  precipitation.
- **Smith period** (`favorability.add_favorability`): approximated as two
  consecutive days each with T2M_MIN >= 10C and >= 11 estimated leaf-wetness
  hours (reusing the same RH/dew-point proxy above rather than a second
  independent formula).
- **"No report = negative"**: not yet applicable while labels are synthetic;
  once real USABlight curation lands, absence of a report will be treated as
  a *proxy* for "no outbreak," not a certainty (reporting is incomplete).

## Headline metrics (on SYNTHETIC labels -- do not cite as the resume number)

Time-series CV (`TimeSeriesSplit`, 5 folds, chronological, never trains on
future rows -- see `tests/test_no_leakage.py`):

| Model | PR-AUC (mean +- std) | ROC-AUC | Brier score |
|---|---|---|---|
| Favorability baseline (no ML) | 0.260 +- 0.033 | 0.754 | 0.199 |
| Logistic regression | **0.326 +- 0.059** | 0.806 | 0.178 |
| LightGBM (HistGradientBoosting fallback*) | 0.247 +- 0.026 | 0.752 | **0.089** |

\* `lightgbm`'s compiled extension failed to load in this environment
(missing `libomp` on macOS); `croprisk.models.common.build_main_model` falls
back to `sklearn.ensemble.HistGradientBoostingClassifier`, per CLAUDE.md
section 2's explicitly sanctioned fallback. Swap in real LightGBM (`brew
install libomp`) for the final resume numbers if available.

On this small, synthetic, 8-location dataset, plain logistic regression edges
out both the favorability baseline and the boosted model on PR-AUC, while the
boosted model has much better-calibrated probabilities (lower Brier). This is
reported honestly rather than cherry-picked -- with only ~76 synthetic events
across 3 seasons, the main model likely has too little signal to show its
usual advantage over a linear baseline; this should be re-checked once real,
denser USABlight labels are in place.

**Spatial holdout** (leave-region-out; 2 of 8 regions skipped, 0 synthetic
positives): PR-AUC mean 0.226 (favorability) / 0.303 (logistic) / 0.209
(LightGBM fallback) across regions, with wide per-region spread (0.05-0.44) --
expected given each region has only ~4-19 synthetic events. The regions the
generator gave near-zero susceptibility (`mountain_west`, `northern_plains`)
also show the lowest PR-AUC, i.e. the spatial split is behaving sensibly, not
randomly.

**Conformal coverage** (MAPIE `SplitConformalClassifier`, LAC score, train =
2021, calibrate = 2022, test = 2023 -- three disjoint, chronologically
ordered season blocks): target 90% coverage, **empirical coverage 88.9%** on
1,712 test rows.

Full metrics: `reports/metrics.json`. Figures: `reports/figures/`.

## Reproducing

```
croprisk fetch     # cached already for the 8 locations in locations.csv
croprisk build      # join + feature engineering -> data/processed/features.parquet
croprisk train      # fit production model artifacts -> models/models.joblib
croprisk evaluate   # time-CV + spatial holdout + conformal coverage -> reports/metrics.json
croprisk report     # risk timelines + outbreak map -> reports/figures/
```
