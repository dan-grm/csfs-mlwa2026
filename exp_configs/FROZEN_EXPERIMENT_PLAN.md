# Frozen experiment plan (confirmatory phase)

**Freeze commit:** `22baac6` — CSFS algorithm and the three locked configs
(`csfs_quality`, `csfs_balanced` [ni-anchor: best], `csfs_fast`) are frozen as of this
commit. No further algorithm tuning is to be driven by benchmark/test performance from
here on; the runs below are **confirmatory**, not exploratory.

Rationale: development decisions (clustering axis, NI margin, the `best` anchor) were made
on synthetic ground truth + validation-set diagnostics (see report/fs_q1, fs_q2,
fs_q3_anchor_validation). To avoid adaptive overfitting to the development benchmark, the
frozen configs are evaluated once on the queue below, with no subsequent tuning.

## Queued experiments (bounded; execute, analyze, report — no code/algorithm changes)

1. **Held-out confirmatory benchmark** — the frozen configs + all baselines on a set of
   datasets NOT used during development (see fs_grid_confirmatory.yaml once datasets are
   confirmed). Purpose: unbiased generalization evidence on untouched tasks.

2. **Anchor ablation (optional)** — full Q2 grid with `ni-anchor: original` (static anchor)
   for csfs_balanced, to show the high-water-mark `best` anchor is both faster and no worse
   than the static one (justifies the `best` choice over the naive static cumulative gate).

3. **Redundancy-vs-variant analysis** — DONE (report/fs_q2/redundancy_vs_variant.{csv,png}).
   Finding: cheap meta-features (mean|corr|, effective-rank ratio) do NOT predict the best
   variant; the separator is task structure (classification/complementary), not linear
   redundancy. Implication: recommend the adaptive `balanced+best` default rather than an
   a-priori variant predictor.

## Budget-robustness study (addresses "the 25% budget is arbitrary/cherry-picked")

A reviewer can argue we picked the n_features where CSFS looks best. Two complementary
experiments answer this. NB: low budgets are the EXPENSIVE end (backward elimination does
more removal steps), so we sweep only where it is cheap and use the adaptive single-run
everywhere else.

### E1 - Tiered budget sweep (claim: the comparison ordering is budget-independent)
- Budgets: 0.10, 0.25, 0.40, 0.55 of n_features (4 spread points; finer adds little).
- Datasets: Tier-1 only (synthetic + cheap real): friedman1, linear_redundant,
  correlated_clusters_k2/k4/k8, diabetes, california_housing, house_16h, eye_movements,
  gesture_phase. Synthetics carry a KNOWN true count -> overlay it; perf plateauing at the
  true count is the cleanest "not cherry-picked" evidence. Expensive real datasets
  (otto/helena/jannis/covertype/year/...) are NOT swept; they are covered by E2.
- Methods: csfs_balanced, csfs_fast, sfs_backward, filter_fvalue, filter_mutinfo; +
  mrmr/boruta/powershap/stability on regression. Seeds: 3.
- Output: perf-vs-budget line curves per dataset; one CD diagram per budget (appendix).
- Code: grid runner must put n_features in the run identity/path (small harness change).
  Config: exp_configs/fs_grid_budget_sweep.yaml.

### E2 (slimmed) - CSFS adaptive-count run (capability, not a comparison)
Decision (design discussion): do NOT bolt NI-stopping onto the baselines. Adding NI-stop
to `singletons` or the filters imports CSFS's own core mechanism, making them CSFS-flavoured
rather than independent competitors (a near-circular comparison). The fairness/cherry-pick
concern is carried by E1 (fixed-budget sweep). E2 keeps only CSFS's OWN adaptive point - it
is not circular (CSFS showing where it natively stops) and gives the "CSFS doesn't need a
budget" story.
- `csfs_balanced + early_stopping`, n_features=2 floor, all 17 datasets, 3 seeds
  (exp_configs/fs_grid_adaptive.yaml). The adaptive count is len(selected_features).
- Output: CSFS's (adaptive count, perf) marked as a dot on the E1 curves. On synthetics the
  dot should land at the known true count (verified: friedman1 -> exactly the 5 informative).
- Baselines stay fixed-budget in E1; no new selector, no `--native-count`.

### Confirmatory-safety
E1/E2 are evaluation-only additions; they do not tune or alter the frozen CSFS algorithm
(22baac6). `--early-stopping` just exposes an existing CSFS code path. -> confirmatory-safe.

### Code status (done)
- grid runner: optional `budgets` sweep with the budget in the run identity/path (done).
- `--early-stopping` flag plumbed through run_fs_benchmark (done; 88 tests pass; friedman1
  adaptive smoke test recovers exactly the 5 informative features).

### Sequencing
1. Run E1 Tier-1 (cheap; mostly synthetic + cheap real) + E2 adaptive (51 runs).
2. Run E1 Tier-2 (expensive; COST-CHECK the dry-run first - SFS at 0.15 on otto/helena is
   the cost driver; trim those cells or drop sfs_backward on them if too large).
3. New budget-sweep analysis (perf-vs-budget curves + adaptive dot); not yet written.

## Q4 - Tight-margin CSFS variant (deliberate v2 un-freeze)

**Config:** `csfs_balanced_tight` — identical to csfs_balanced (hierarchical/pearson/average/g3,
bootstrap_quantile, ni-anchor: best) except `ni-margin: 0.01` (1% relative instead of 2%).

**Rationale:** the 2% margin can pass whole-cluster removals that bundle a mildly complementary
feature (~1.5% individual contribution) with redundant ones. A 1% margin blocks such clusters
at the cluster tier; at feature-level, truly redundant features (~0% contribution) still pass
while complementary ones (>1%) are protected. This is a parameter change only — no algorithm
or code change; same NI philosophy.

**Scope:** full Q2 dataset suite (17 datasets, 5 seeds Tier-1 / 3 seeds Tier-2 = 75 runs).
Results land in `fs_benchmark_results/q2/` under config name `csfs_balanced_tight`.
Config: `exp_configs/fs_grid_q4_tight_margin.yaml`. Launched: 2026-06-26.

**Success criteria:** csfs_balanced_tight ≥ csfs_balanced on complementary-signal datasets
(year, helena, gesture_phase) without regressing on redundancy-dominant ones (correlated_clusters,
linear_redundant, friedman1). If it dominates csfs_balanced everywhere, it becomes the new
default. If it regresses on redundancy datasets, we document the tradeoff.

## Execution constraints (autonomous/unattended runs)

- No `git push`, no network/external actions, no destructive operations.
- No changes to the CSFS algorithm or configs driven by results (preserves the freeze).
- Results + analysis written under report/; a summary report queued for review.
- Anything consequential or ambiguous is parked with a note rather than decided unattended.
