# RE8 — Full backward-elimination frontier (per-count accuracy curve)

**Status:** SPEC / pilot design (2026-07-22). Implementation in progress (green-lit 2026-07-28).

**Motivation.** Every renewables experiment except the adaptive-count ones (RE4/RE7) reports a
*single* fixed feature budget. That invites the reviewer question "why this K?" RE8 removes the
question by sweeping the **entire** accuracy-vs-count curve with a strong greedy reference, so
CSFS's chosen point can be shown *on* the curve rather than compared at one hand-picked budget.
RE8 **replaces** RE1's fixed-budget tables as the headline performance artifact; the specific K
that RE1 reported becomes a vertical slice of the RE8 curve.

## What this is NOT

Not an oracle / upper bound. Greedy backward elimination is a heuristic in the same family as
CSFS; it is not guaranteed to find the best K-feature subset (that is combinatorial). RE8 is a
**strong, well-tuned reference frontier**, not something CSFS "cannot beat." If CSFS occasionally
beats it at some K — because clustering avoided a bad early greedy removal that the greedy path
locked in — that is a *win for CSFS*, not a baseline bug. Frame accordingly.

## Locked design decisions (agreed in design discussion 2026-07-22)

1. **Direction:** SFS-backward, full sweep from all features down to 2 (floor), one asset at a time.
   Backward matches CSFS (both are removal-based) -> apples-to-apples.
2. **HPO granularity = R repeats per count** (not per candidate). At each retained K, run HPO
   **R times** (different seeds) on the current surviving set. This is a small constant multiplier
   on the already-built `hpo.mode: per_iteration` path — total **O(N*R)** HPO searches per
   asset-seed, *not* the O(N^2) per-candidate blow-up (which is infeasible and was ruled out).
3. **Robust removal decision:** the feature removed at each step is the least-useful one by the
   **median** removal-score across the R repeats (+ the existing per-candidate bootstrap underneath).
   Bootstrap kills data/eval variance; the R repeats kill HPO/optimizer variance — orthogonal, both
   kept. Rationale: a single unlucky HPO draw can trigger a wrong removal, and because backward
   elimination is **path-dependent**, one bad removal corrupts the entire rest of the descent.
   A production user makes one run and trusts it -> the selection must be reproducible-in-expectation.
4. **One descent, all K (warm):** a single backward pass records the full trajectory; every K falls
   out of that one pass. We do NOT restart the descent per target count. (This is simply what
   backward elimination is — the value is recording every intermediate K instead of stopping at one.)
5. **Split hygiene:** feature selection + HPO see only train/validation (temporal
   expanding-window folds, reusing the RE5 `n_val_folds` machinery); the final 25% test window is
   untouched during selection and used only for the reported test curve. Matches RE5 discipline.
6. **Method-agnostic harness:** the sweep takes the FS method as a parameter and emits a long-form
   `(method, asset, type, seed, K, val_score, test_score, feature_set)` table, so mRMR / Boruta /
   etc. curves can be added later as extra series on the same plot without a new code path.

## Cost driver + mitigation (the reason this needs a pilot)

The dominant cost is NOT the FS-side HPO — it is the **test-fit protocol**. The main pipeline's
final test metric uses a warmup + 10 refits (~33 min per wind run). Reusing that at *every* K on
the descent (44 steps for wind-dt) is ~24 h/asset-seed -> infeasible for 14 assets * 3 seeds.

**Mitigation (folds into decision 2):** the R per-count HPO searches already produce R tuned models
per K. Get the K's **test-curve point from those R models directly** — refit each of the R best
configs on train, score on the held-out test -> R test points per K (mean +/- CI). This reuses the
selection-side compute for the test curve instead of a separate 10-fit protocol. Expected per-K
cost ~= R HPO searches (val) + candidate-scan retrains (fixed-HP, cheap) + R test refits (cheap).
The pilot's job is to confirm the resulting per-asset wall-clock extrapolates to a feasible matrix.

## What already exists vs. what is new

Exists:
- Per-count HPO: `hpo.mode: per_iteration` (CSFS path). **Note:** plain SFS is explicitly blocked
  from per_iteration HPO (`run_single_experiment.py`). The frontier is implemented as a **standalone
  module** (not by repurposing the frozen CSFS class) so the freeze (22baac6) is untouched; it reuses
  the shared model/HPO/scoring/bootstrap helpers, not the CSFS fit loop.
- Temporal expanding-window validation folds (RE5 `n_val_folds`).
- Bootstrap scoring.

New (to implement):
- **Standalone greedy backward frontier** with per-count **R-repeat HPO** and median-aggregated
  removal decision.
- **Full-trajectory recording** (val_score + feature_set at every K).
- **Per-K test-curve readout** from the R tuned models (the mitigation above).
- **Sweep execution path + launcher wiring** — see below.

## Launcher wiring

The existing single-run flow does one-FS -> one-test-fit. A frontier run is one-FS-sweep ->
per-K-test-fit within a **single launcher job** (so the warm descent of decision 4 is preserved;
one job = one (asset, type, seed) -> the whole curve). Therefore:
- The matrix varies `(dataset.domain, asset_id, type, random_seed)` only — **no `n_features`
  dimension** (K is swept inside the job, not across jobs).
- A new run mode flag (e.g. `feature_selection.sweep: full`) branches `run_single_experiment` into
  the sweep path. Matrix YAML mirrors `matrices/renewables_re5_robust.yaml` minus the n_features
  dimension/constraints, plus the sweep flag and R.

## Pilot spec (locked 2026-07-22)

- **Assets:** 1 wind digital-twin (many features — the expensive corner) + 1 PV site (cheap corner),
  to bracket both cost extremes. Concrete: wind T-<tbd> digital_twin + PV station-<tbd>.
- **Method:** SFS-backward, full sweep N->2.
- **R = 5** HPO repeats/count, median aggregation; **fixed FLAML budget at every count** (else
  smaller K silently gets more search-per-feature and the curve tilts).
- **Outer seeds:** 3 independent full passes -> measure removal-order agreement (validates the
  decision-3 "reproducible-in-expectation" claim empirically).
- **Splits:** temporal expanding-window for selection; final 25% held out for the test curve.
- **Deliverables the pilot must produce:**
  1. per-asset wall-clock -> extrapolate the 14x3 matrix feasibility (go/no-go on full RE8).
  2. removal-order agreement across the 3 outer seeds (the path-stability evidence).
  3. the frontier curve with CI band -> eyeball legibility / smoothness vs. the HPO noise floor.

## Open / parked

- **Fairness to CSFS in the eventual comparison (note (b), parked):** if this reference gets
  R-repeat median-robust removals but CSFS's gate runs on a single HPO draw, any case where CSFS
  removes "worse" is confounded. For the *cost* story the asymmetry is fine (the R x dearer reference
  only ties CSFS). For any *decision-quality* claim, either give CSFS the same R-repeat gate or state
  the reference is decision-advantaged. Decide when wiring the CSFS-vs-frontier comparison — does NOT
  block the pilot (pilot is SFS-only).
- **Extending to other methods** (mRMR/Boruta/...): design decision 6 keeps the door open; not scoped.

## Confirmatory-safety

RE8 is evaluation-only: standalone frontier module + launcher wiring. It does not tune or alter the
frozen CSFS algorithm (22baac6). Confirmatory-safe.
