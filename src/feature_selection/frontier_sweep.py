"""
RE8 - full backward-elimination frontier (per-count accuracy curve).

A standalone greedy backward-elimination sweep that records the *entire*
accuracy-vs-count trajectory (every K from all-features down to a floor) rather than
stopping at a single budget. Its purpose is a strong, well-tuned reference frontier
against which CSFS's chosen point can be plotted -- see exp_configs/RE8_FRONTIER_PLAN.md.

Design (locked 2026-07-22):
- Per-count HPO repeated R times (different seeds) on the *current surviving set*, with
  the removal decision taken on the **median** removal-score across the R repeats. This
  makes the (path-dependent) removal decision reproducible-in-expectation: a single
  unlucky HPO draw cannot silently steer the whole descent. R HPO searches per count ->
  O(N*R) HPO total, not the O(N^2) per-candidate blow-up.
- One warm descent records all K (backward elimination is inherently sequential; we just
  log every intermediate K instead of stopping at one).
- Split hygiene: selection + HPO see only train/validation (temporal expanding-window
  folds, same construction as the RE5 robust gate); the held-out test window is scored
  only for the reported test curve, never during selection.
- The per-K **test** point is read off the R tuned models directly (refit each on the full
  train+val, score on test) instead of a separate expensive warmup+refit protocol.

This module deliberately does NOT reuse the frozen CSFS class (freeze 22baac6); it reuses
only the shared model/HPO/scoring/bootstrap helpers so its numbers stay comparable.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from flaml import AutoML
from joblib import Parallel, delayed
from sklearn.base import clone

from data.data_processing import DataUtils
from models.models import get_automl_with_registered_models
from utils.eval import aggregate, evaluate_on_test_set


def build_expanding_window_cv(
    datetimes: pd.Series,
    gap: pd.Timedelta,
    val_ratio: float,
    n_val_folds: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build the temporal validation folds used for feature selection.

    Mirrors ``ClusterSequentialFeatureSelector``'s construction so the frontier's
    validation signal is identical to the RE5 robust gate:
    - ``n_val_folds == 1``: a single tail split of size ``val_ratio``.
    - ``n_val_folds == K > 1``: K+1 equal consecutive time blocks; fold i trains on
      blocks 1..i and validates on block i+1 (expanding window, ``gap`` respected).

    :return: list of ``(train_idx, val_idx)`` numpy index arrays.
    """
    if not isinstance(n_val_folds, int) or n_val_folds < 1:
        raise ValueError(f"n_val_folds must be a positive integer, got {n_val_folds!r}")
    if n_val_folds == 1:
        train_idx, val_idx = DataUtils.get_time_split_indices(
            datetimes, gap=gap, split_ratio=(1 - val_ratio, val_ratio)
        )
        return [(train_idx, val_idx)]
    k = n_val_folds
    ratios = [1.0 / (k + 1)] * k
    ratios.append(1.0 - sum(ratios))
    blocks = DataUtils.get_time_split_indices(
        datetimes, gap=gap, split_ratio=tuple(ratios)
    )
    return [(np.concatenate(blocks[: i + 1]), blocks[i + 1]) for i in range(k)]


def _make_bootstrap_indices(
    sizes: list[int], n_bootstrap: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Fixed bootstrap resample indices (one ``(n_bootstrap, size)`` matrix per entry).

    Fixed once and reused across every K / candidate / repeat so all scores are paired and
    shape-compatible (matches CSFS's fixed-bootstrap-indices discipline)."""
    return [
        rng.integers(low=0, high=size, size=(n_bootstrap, size)) for size in sizes
    ]


def _tune_repeats_on_folds(
    X: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    cv: list[tuple[np.ndarray, np.ndarray]],
    automl_settings: dict,
    n_repeats: int,
    base_seed: int,
    hpo_workers: int = 1,
) -> list[list[Any]]:
    """
    Run HPO ``n_repeats`` times per fold on the current surviving ``features``.

    Each (repeat, fold) tunes an independent FLAML search (distinct seed) on that fold's
    training block and returns the tuned-but-unfitted estimator (``clone`` of the best
    model) so it can be cheaply refit on any feature subset during the candidate scan.

    The ``n_repeats * n_folds`` searches are mutually independent, so they are run
    concurrently (``hpo_workers`` worker **processes**, each search forced single-threaded
    to avoid oversubscribing the run's pinned CPUs). Processes, not threads: FLAML's search
    driver keeps per-run global state and is not thread-safe (concurrent in-process fits
    fail in the trial scheduler). Seeds are a pure function of (repeat), never of scheduling
    order, so results are identical regardless of ``hpo_workers``.

    :return: ``tuned[r][f]`` = unfitted sklearn estimator carrying repeat r / fold f's
        tuned hyperparameters.
    """
    estimator_name = automl_settings["estimator_list"][0]

    def _tune_one(r: int, f: int) -> Any:
        train_idx = cv[f][0]
        automl: AutoML = get_automl_with_registered_models([estimator_name])
        settings = {**automl_settings, "seed": base_seed + r, "n_jobs": 1, "verbose": 0}
        automl.fit(
            X.iloc[train_idx].loc[:, features],
            y[train_idx],
            **settings,
        )
        return clone(automl.model.estimator)

    tasks = [(r, f) for r in range(n_repeats) for f in range(len(cv))]
    results = Parallel(n_jobs=hpo_workers, backend="loky")(
        delayed(_tune_one)(r, f) for r, f in tasks
    )
    # Re-shape the flat result list back into tuned[r][f] (task order is row-major).
    n_folds = len(cv)
    return [
        list(results[r * n_folds : (r + 1) * n_folds]) for r in range(n_repeats)
    ]


def _score_subset_on_folds(
    X: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    cv: list[tuple[np.ndarray, np.ndarray]],
    tuned_repeat: list[Any],
    metrics: dict,
    scoring: str,
    aggregation_mode: str,
    val_bootstrap_indices: list[np.ndarray],
) -> float:
    """
    Score ``features`` for a single HPO repeat: refit that repeat's per-fold tuned
    estimator on each fold's training block (restricted to ``features``), bootstrap-score
    the fold's validation block, aggregate within the fold, then take the **worst fold**
    (consistent with the all-folds-must-pass robust-gate philosophy).

    :return: worst-fold aggregated primary score (higher is better).
    """
    fold_scores = []
    for f, (train_idx, val_idx) in enumerate(cv):
        est = clone(tuned_repeat[f])
        # Single-threaded refit: the candidate scan parallelises across candidates
        # (threading), so per-fit BLAS/OMP threads would oversubscribe the run's pinned
        # CPUs. Keep tuned hyperparameters; only cap intra-fit parallelism.
        try:
            est.set_params(n_jobs=1)
        except (ValueError, AttributeError):
            pass
        est.fit(X.iloc[train_idx].loc[:, features], y[train_idx])
        val_metrics = evaluate_on_test_set(
            est,
            X.iloc[val_idx].loc[:, features],
            y[val_idx],
            scoring=metrics,
            bootstrap_sample_size=val_bootstrap_indices[f].shape[0],
            test_set_bootstrap=True,
            bootstrap_indices=val_bootstrap_indices[f],
        )
        fold_scores.append(aggregate(aggregation_mode, val_metrics[scoring]))
    return float(min(fold_scores))


def _median_score(
    X: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    cv: list[tuple[np.ndarray, np.ndarray]],
    tuned: list[list[Any]],
    metrics: dict,
    scoring: str,
    aggregation_mode: str,
    val_bootstrap_indices: list[np.ndarray],
) -> float:
    """Median (across the R HPO repeats) of the worst-fold score of ``features``."""
    per_repeat = [
        _score_subset_on_folds(
            X, y, features, cv, tuned[r], metrics, scoring, aggregation_mode,
            val_bootstrap_indices,
        )
        for r in range(len(tuned))
    ]
    return float(np.median(per_repeat))


def _test_curve_point(
    X_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    features: list[str],
    tuned: list[list[Any]],
    metrics: dict,
    scoring: str,
    aggregation_mode: str,
    test_bootstrap_indices: np.ndarray,
) -> list[float]:
    """
    Held-out test point for ``features`` read off the R tuned models (the cost mitigation):
    for each repeat, refit its **last-fold** estimator (tuned on the largest expanding
    window, i.e. nearest to full train+val) on the *entire* train+val restricted to
    ``features``, and bootstrap-score the held-out test block.

    :return: list of R aggregated test scores (one per repeat) -> mean +/- CI downstream.
    """
    scores = []
    for r in range(len(tuned)):
        est = clone(tuned[r][-1])
        est.fit(X_train_val.loc[:, features], y_train_val)
        test_metrics = evaluate_on_test_set(
            est,
            X_test.loc[:, features],
            y_test,
            scoring=metrics,
            bootstrap_sample_size=test_bootstrap_indices.shape[0],
            test_set_bootstrap=True,
            bootstrap_indices=test_bootstrap_indices,
        )
        scores.append(float(aggregate(aggregation_mode, test_metrics[scoring])))
    return scores


def run_frontier_sweep(
    X_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    datetimes_train_val: pd.Series,
    *,
    model_name: str,
    automl_settings: dict,
    metrics: dict,
    scoring: str = "neg_rmse",
    aggregation_mode: str = "median",
    n_val_folds: int = 1,
    val_ratio: float = 1.0 / 3.0,
    gap: pd.Timedelta = pd.Timedelta("1D"),
    n_repeats: int = 5,
    floor: int = 2,
    n_bootstrap: int = 100,
    candidate_workers: int = 1,
    hpo_workers: int = 1,
    random_seed: int = 42,
    method_name: str = "sfs-backward-frontier",
) -> pd.DataFrame:
    """
    Greedy backward-elimination frontier over one asset.

    Descends from the full feature set to ``floor`` features. At each retained size K it:
      1. runs HPO ``n_repeats`` times on the current surviving set (per fold);
      2. records the K's validation point (median-over-repeats worst-fold score) and its
         held-out test point (R test scores read off the tuned models);
      3. (if K > floor) removes the feature whose removal is *least harmful* by the
         **median** removal-score across the R repeats, then descends.

    ``hpo_workers`` and ``candidate_workers`` parallelise the two (sequential) phases of a
    step; both run single-threaded fits, so each may be set up to the run's pinned core
    count without oversubscription. Neither changes the result, only the wall-clock.

    :return: one row per K with columns ``k``, ``val_score``, ``test_score_mean``,
        ``test_score_std``, ``test_scores`` (list of R), ``removed_feature`` (the feature
        dropped to reach K-1; None at the floor), ``features`` (list, the surviving set at
        K), ``k_hpo_seconds`` (wall-clock of this step's HPO), ``k_scan_seconds``
        (wall-clock of this step's candidate scan). Ordered from K = N down to ``floor``.
    """
    all_features = list(X_train_val.columns)
    n_features = len(all_features)
    if floor < 1 or floor > n_features:
        raise ValueError(f"floor must be in [1, {n_features}], got {floor}")

    cv = build_expanding_window_cv(datetimes_train_val, gap, val_ratio, n_val_folds)
    rng = np.random.default_rng(random_seed)
    val_bootstrap_indices = _make_bootstrap_indices(
        [len(val_idx) for _, val_idx in cv], n_bootstrap, rng
    )
    test_bootstrap_indices = _make_bootstrap_indices([len(X_test)], n_bootstrap, rng)[0]

    survivors = list(all_features)
    rows: list[dict] = []
    while True:
        k = len(survivors)
        logging.info(f"[frontier] K={k}: tuning {n_repeats} repeats x {len(cv)} folds.")
        t0 = time.perf_counter()
        tuned = _tune_repeats_on_folds(
            X_train_val, y_train_val, survivors, cv, automl_settings,
            n_repeats, base_seed=random_seed, hpo_workers=hpo_workers,
        )
        t_hpo = time.perf_counter() - t0

        val_score = _median_score(
            X_train_val, y_train_val, survivors, cv, tuned, metrics, scoring,
            aggregation_mode, val_bootstrap_indices,
        )
        test_scores = _test_curve_point(
            X_train_val, y_train_val, X_test, y_test, survivors, tuned, metrics,
            scoring, aggregation_mode, test_bootstrap_indices,
        )

        removed_feature = None
        t_scan = 0.0
        if k > floor:
            t1 = time.perf_counter()
            # Candidate scan: score each S\{c} under all R repeats; drop the c whose
            # removal keeps the median worst-fold score highest (least harmful).
            def _candidate_median(c: str) -> float:
                reduced = [f for f in survivors if f != c]
                return _median_score(
                    X_train_val, y_train_val, reduced, cv, tuned, metrics, scoring,
                    aggregation_mode, val_bootstrap_indices,
                )

            cand_scores = Parallel(n_jobs=candidate_workers, backend="threading")(
                delayed(_candidate_median)(c) for c in survivors
            )
            t_scan = time.perf_counter() - t1
            removed_feature = survivors[int(np.argmax(cand_scores))]

        rows.append(
            {
                "method": method_name,
                "k": k,
                "val_score": val_score,
                "test_score_mean": float(np.mean(test_scores)),
                "test_score_std": float(np.std(test_scores)),
                "test_scores": list(test_scores),
                "removed_feature": removed_feature,
                "features": list(survivors),
                "k_hpo_seconds": t_hpo,
                "k_scan_seconds": t_scan,
            }
        )
        logging.info(
            f"[frontier] K={k}: val={val_score:.5f} test={np.mean(test_scores):.5f} "
            f"remove={removed_feature} (hpo {t_hpo:.1f}s, scan {t_scan:.1f}s)."
        )

        if k <= floor:
            break
        survivors = [f for f in survivors if f != removed_feature]

    return pd.DataFrame(rows)
