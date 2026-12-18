"""Tests for the RE8 backward-elimination frontier sweep (src/feature_selection/frontier_sweep.py)."""

import numpy as np
import pandas as pd
import pytest

from config.constants import Constants
from feature_selection.frontier_sweep import (
    build_expanding_window_cv,
    run_frontier_sweep,
)


@pytest.fixture
def datetimes():
    return pd.Series(pd.date_range("2020-01-01", periods=360, freq="h"))


def test_single_fold_is_tail_split(datetimes):
    cv = build_expanding_window_cv(datetimes, pd.Timedelta("1h"), val_ratio=1 / 3, n_val_folds=1)
    assert len(cv) == 1
    train_idx, val_idx = cv[0]
    # temporal order: the whole validation block comes after the whole training block
    assert train_idx.max() < val_idx.min()
    # roughly a 2/3 - 1/3 split
    assert 0.28 < len(val_idx) / (len(train_idx) + len(val_idx)) < 0.38


def test_expanding_window_folds(datetimes):
    k = 3
    cv = build_expanding_window_cv(datetimes, pd.Timedelta("1h"), val_ratio=1 / 3, n_val_folds=k)
    assert len(cv) == k
    train_sizes = [len(tr) for tr, _ in cv]
    val_sizes = [len(va) for _, va in cv]
    # training window expands monotonically
    assert train_sizes[0] < train_sizes[1] < train_sizes[2]
    # validation blocks are (approximately) equal-sized
    assert max(val_sizes) - min(val_sizes) <= 2
    # each fold's validation block is strictly after its own training block
    for tr, va in cv:
        assert tr.max() < va.min()
    # fold i validates on the block fold i+1 trains on (expanding) -> no val/train leak within a fold
    for tr, va in cv:
        assert len(np.intersect1d(tr, va)) == 0


def test_invalid_n_val_folds(datetimes):
    with pytest.raises(ValueError):
        build_expanding_window_cv(datetimes, pd.Timedelta("1h"), 1 / 3, 0)


def _sweep(**overrides):
    rng = np.random.default_rng(0)
    n = 360
    dt = pd.Series(pd.date_range("2020-01-01", periods=n, freq="h"))
    X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(5)})
    y = (2.0 * X["f0"] + 1.3 * X["f1"] + 0.05 * rng.normal(size=n)).values
    split = int(n * 0.75)
    automl_settings = {
        "estimator_list": ["lgbm"],
        "task": "regression",
        "metric": "mse",
        "max_iter": 3,
        "time_budget": None,
        "early_stop": True,
        "eval_method": "holdout",
        "split_ratio": 0.2,
        "split_type": "time",
        "verbose": 0,
        "n_jobs": 1,
        "train_time_limit": 20,
        "retrain_full": False,
    }
    params = dict(
        X_train_val=X.iloc[:split],
        y_train_val=y[:split],
        X_test=X.iloc[split:],
        y_test=y[split:],
        datetimes_train_val=dt.iloc[:split],
        model_name="lgbm",
        automl_settings=automl_settings,
        metrics=Constants.METRICS,
        n_val_folds=1,
        n_repeats=2,
        floor=2,
        n_bootstrap=10,
        random_seed=42,
    )
    params.update(overrides)
    return run_frontier_sweep(**params)


def test_parallelism_does_not_change_results():
    """hpo_workers / candidate_workers are pure wall-clock levers: same seeds, same curve."""
    serial = _sweep(hpo_workers=1, candidate_workers=1)
    parallel = _sweep(hpo_workers=4, candidate_workers=4)
    assert list(serial["removed_feature"]) == list(parallel["removed_feature"])
    np.testing.assert_allclose(
        serial["val_score"].to_numpy(), parallel["val_score"].to_numpy()
    )
    np.testing.assert_allclose(
        serial["test_score_mean"].to_numpy(), parallel["test_score_mean"].to_numpy()
    )


@pytest.fixture
def frontier_result():
    rng = np.random.default_rng(0)
    n = 360
    dt = pd.Series(pd.date_range("2020-01-01", periods=n, freq="h"))
    # 5 features: f0/f1 informative (f0 strongest), f2..f4 pure noise
    X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(5)})
    y = (2.0 * X["f0"] + 1.3 * X["f1"] + 0.05 * rng.normal(size=n)).values
    split = int(n * 0.75)
    automl_settings = {
        "estimator_list": ["lgbm"],
        "task": "regression",
        "metric": "mse",
        "max_iter": 3,
        "time_budget": None,
        "early_stop": True,
        "eval_method": "holdout",
        "split_ratio": 0.2,
        "split_type": "time",
        "verbose": 0,
        "n_jobs": 1,
        "train_time_limit": 20,
        "retrain_full": False,
    }
    return run_frontier_sweep(
        X_train_val=X.iloc[:split],
        y_train_val=y[:split],
        X_test=X.iloc[split:],
        y_test=y[split:],
        datetimes_train_val=dt.iloc[:split],
        model_name="lgbm",
        automl_settings=automl_settings,
        metrics=Constants.METRICS,
        n_val_folds=1,
        n_repeats=2,
        floor=2,
        n_bootstrap=10,
        random_seed=42,
    )


def test_descent_records_every_k(frontier_result):
    # one row per K from N=5 down to the floor=2, in order
    assert list(frontier_result["k"]) == [5, 4, 3, 2]


def test_surviving_set_shrinks_by_one_each_step(frontier_result):
    feats = list(frontier_result["features"])
    for prev, nxt in zip(feats, feats[1:]):
        assert set(nxt) < set(prev)
        assert len(prev) - len(nxt) == 1


def test_removed_feature_none_only_at_floor(frontier_result):
    removed = list(frontier_result["removed_feature"])
    assert all(r is not None for r in removed[:-1])
    assert removed[-1] is None
    # the removed feature at each step is exactly the one that leaves the next surviving set
    feats = list(frontier_result["features"])
    for i in range(len(feats) - 1):
        assert removed[i] == (set(feats[i]) - set(feats[i + 1])).pop()


def test_test_curve_columns_present(frontier_result):
    for col in ["test_score_mean", "test_score_std", "test_scores", "val_score"]:
        assert col in frontier_result.columns
    # R test scores recorded per K (n_repeats=2)
    assert all(len(ts) == 2 for ts in frontier_result["test_scores"])


def test_informative_features_survive(frontier_result):
    # the two informative features should be the ones left at the floor
    assert set(frontier_result.iloc[-1]["features"]) == {"f0", "f1"}
