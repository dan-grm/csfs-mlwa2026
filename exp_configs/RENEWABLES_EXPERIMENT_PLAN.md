# Renewables experiment plan (paper revision — application study)

**Goal:** re-submission to *Machine Learning with Applications*. The renewables experiments are the
application half of the two-fold contribution (method = benchmark study, already complete; see
`paper_findings_summary.md`). All CSFS algorithm/config decisions are frozen (22baac6 + Q4 addendum);
everything below is **confirmatory application work** — no algorithm tuning on these datasets.

## Reviewer feedback → experiment/analysis mapping

| # | Reviewer point | Addressed by |
|---|---|---|
| 1 | Multiple turbines/stations | RE1: all 4 EDP turbines + all 10 PVOD stations |
| 2 | Formal NI test + pseudocode | Paper writing (formal definition exists in findings summary) |
| 3 | Clustering-strategy ablation | RE3 (renewables-native slim ablation) + Q1 benchmark evidence |
| 4 | Stronger baselines (mRMR, PowerSHAP, Boruta, stability) | RE1 includes all four (renewables = regression → all applicable) |
| 5 | Domain insights (why features matter) | A2 analysis: selection-frequency maps, physical interpretation |
| 6 | Efficiency in operational context | A3 analysis: multi-site total FS cost (14 assets × 2 tasks × retraining) |
| 7 | Honest discussion of contradictions | Discussion: Q4 margin dual role + any renewables losses reported as-is |
| 8 | Figure/table design | A1–A3 produce reference-quality figures (CD diagrams, heatmaps) |
| 9 | Deployment pathway | forecast_available (NWP-drivable → day-ahead forecast) vs digital_twin framing; RE4 adaptive count |

## Data inventory (verified 2026-07-07)

- **EDP wind** (10-min SCADA+metmast, 2016–2017): T01, T06, T07, T11 — ~85–87k rows each.
  Feature sets: forecast_available = 18, digital_twin = 51.
- **PVOD solar** (15-min, NWP+LMD): station00–09 — 5.3k–16.6k daytime rows.
  Feature sets: forecast_available = 28 (NWP-based → true day-ahead forecasting), digital_twin = 51 (adds LMD).
- Both mapped X_t → y_t (power). PVOD's NWP features make the forecast_available setting a *genuine*
  forecast task (inputs are forecasts issued earlier), not a proxy.

## RE1 — Main multi-asset benchmark

- **Assets:** 14 (4 wind + 10 pv). **Feature-set types:** forecast_available, digital_twin.
- **Methods (10):** csfs_quality, csfs_balanced, csfs_fast (frozen configs), sfs_backward,
  filter_fvalue, filter_mutinfo, mrmr, boruta, powershap, stability.
- **Model:** lgbm (wrapper + downstream; FLAML HPO per_iteration for CSFS, on for SFS, off for
  filters/baselines; identical full-HPO test-fit protocol for every method → fair downstream comparison).
- **Budget:** 25% of available features → wind-fa: 5/18, pv-fa: 7/28, dt: 13/51.
- **Seeds:** 3 (42, 43, 44).
- **All-features reference:** mutual_info with n_features = all (selects everything) per
  (asset, type, seed) → downstream all-features baseline for perf_vs_all. +84 runs.
- **Runs:** 14 × 2 × 10 × 3 = 840 (+84 reference) = **924**.

## RE2 — Model-family sensitivity (subset)

Show conclusions are not lgbm-specific. csfs_balanced + sfs_backward + filter_fvalue + all-features
reference × {mlp} × all 14 assets × forecast_available only × 3 seeds = **168 runs**.
(User decision 2026-07-07: drop xgboost — too close to lgbm to add information; the lgbm
comparison columns come from RE1. mlp is the meaningfully different model family.)

## RE3 — Clustering-strategy ablation on renewables (reviewer pt 3)

csfs_balanced with clustering ∈ {hierarchical/pearson (default), kmedoids/distance_correlation,
feature_importance, random, singletons} on 2 turbines (T01, T11) + 3 stations (00, 03, 07) × both
types × 3 seeds = 5 × 5 × 2 × 3 = **150 runs**. `singletons` isolates the clustering contribution
(CSFS→NI-gated per-feature backward elimination); `random` is the placebo control.

## RE4 — CSFS adaptive feature count (deployment story)

csfs_balanced + early_stopping (existing frozen code path; needs a one-line config plumb in
run_single_experiment — currently hardcoded False), n_features floor = 2, all 14 assets × 2 types ×
3 seeds = **84 runs**. Output: per-site "how many features do you actually need" → operational insight
(sensor cost / NWP subscription scope), mirrors E2 on the benchmark side.

## RE5 — Environment-robust NI validation (v3 un-freeze #2, user-approved 2026-07-08)

Diagnosis of the wind calendar-feature failure (see report/renewables/FINDINGS.md): the NI test
correctly measured that removing DayOfYear costs ~38 RMSE units on the (single, late) validation
window — year-over-year seasonal memorization genuinely transfers into any window whose
day-of-year range the training year covers; only early windows (train < 1 year) expose the
fragility (T01: +114% early vs −8.5% late). Fix: `non_inferiority.n_val_folds: K` — K
expanding-window validation folds, NI must pass in EVERY window (intersection-union test,
level-α overall without adjustment). Implemented in `ClusterSequentialFeatureSelector`
(new tests: tests/test_robust_validation.py; 93 tests pass). RE5: csfs-balanced-robust (K=3),
7 assets × 2 types × 3 seeds = 42 runs (`matrices/renewables_re5_robust.yaml`); success =
calendar features rejected on wind-fa and rel_rmse recovered toward the filter level, without
regressing on pv.

## Out of scope (recommendation)

- **Lag features / sliding-window forecasting:** deferred to future work. The PVOD NWP setting already
  realizes true forecasting; adding lags changes the problem definition, requires a new windowing
  pipeline, and dilutes the FS contribution. Noted in the paper as future work.
- **gp / rf / torch models in the main grid:** cost without reviewer demand.

## Cost calibration (measured on this machine, n_jobs=2 per run)

| Corner | Wall time |
|---|---|
| pv station05, fa (28→7), csfs_balanced | 2.3 min (FS 12 s + 10 test fits) |
| wind T11, dt (51→13), csfs_balanced | 50 min (FS 16 min; test-fit phase ~33 min dominates) |
| wind T11, dt (51→13), sfs_backward | 60 min (FS 31 min) |

Note: the FLAML test-fit protocol (warm-up + 10 refits) is a fixed ~33 min floor for every wind run
regardless of FS method. Budgets in the final matrices use the lgbm raw-circular feature view:
wind-fa 4/15, wind-dt 12/46, pv-fa 5/20, pv-dt 9/37 (mlp encoded view in RE2: wind-fa 5/18, pv-fa 7/28).

Extrapolated totals: RE1 ≈ 290 run-hours (264 wind runs à ~45 min + 660 pv runs à ~8 min),
RE3 ≈ 45 run-hours, RE4 ≈ 35 run-hours, RE2 (mlp) pilot-dependent. At ~120 concurrent
2-CPU slots on the 256-core box: roughly an overnight campaign.

## Status

- 2026-07-07: RE1 (924) + RE3 (120) + RE4 (84) launched via `scripts/run_renewables_campaign.sh`
  (`--mode parallel --max-cpus 128`, log: `logs/renewables/campaign_re1_re3_re4.log`).
  Pilot verification: all 10 method-family pilots pass end-to-end on pv-05 (incl. the four
  literature baselines, the all-features reference, csfs_fast collapse tier, adaptive early stop,
  and mlp CSFS/SFS). mlp-SFS FS = 6 min on the smallest station → RE2 is tractable; RE2 launches
  after the main campaign finishes.
- Aggregation tooling: `src/analyze_renewables.py collect` → `report/renewables/{runs,features}.csv`.

## Execution

- Matrix YAMLs under `exp_configs/matrices/renewables_re{1..4}.yaml`, run via
  `run_paper_experiments.py run ... --mode parallel` (launcher: subprocess + taskset CPU pinning,
  memory-aware). `random_seed` as a matrix dimension, seed in run name.
- Constraints: no git push; runs write to `logs/renewables/...`; analysis to `report/`.

## Analysis deliverables (after runs)

- **A1 — Performance:** per-domain CD diagrams (wind/pv × fa/dt), RMSE + perf_vs_all tables,
  win/tie/loss vs SFS; consistency with benchmark-study conclusions.
- **A2 — Domain insights:** feature-selection frequency heatmap (features × assets × methods),
  cross-asset selection stability (Jaccard), physical interpretation (PV: GHI/irradiance family,
  airmass, zenith; wind: wind speed family, direction, shear/TI), NWP vs LMD value (fa vs dt delta).
- **A3 — Operational efficiency:** total multi-site FS wallclock (CSFS vs SFS summed over assets),
  framed as repeated-retraining cost; adaptive-count per site (RE4).
