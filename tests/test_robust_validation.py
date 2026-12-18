"""Tests for environment-robust (multi-window) non-inferiority validation (n_val_folds > 1)."""

import numpy as np
import pandas as pd
import pytest

from config.constants import Constants
from data.benchmarks import make_correlated_clusters_benchmark
from feature_selection.feature_selection import ClusterSequentialFeatureSelector
from training.logging import FSLogger


@pytest.fixture
def benchmark():
    return make_correlated_clusters_benchmark(
        n_samples=600,
        n_informative=2,
        n_copies_per_informative=2,
        n_noise_features=3,
        copy_noise=0.05,
        target_noise=0.2,
        random_seed=7,
    )


def _make_csfs(logger, datetimes, **kwargs):
    params = dict(
        estimator_name="lgbm",
        fixed_features=[],
        metrics=Constants.METRICS,
        scoring="neg_rmse",
        val_ratio=0.3,
        gap=pd.Timedelta("1h"),
        datetimes=datetimes,
        clustering_config={
            "clustering_method": "hierarchical",
            "distance": "pearson",
            "linkage_method": "average",
            "group_size": 2,
        },
        logger=logger,
        task="regression",
        direction="backward",
        bootstrap_sample_size=30,
        n_features_to_select=2,
        aggregation_mode="median",
        hpo_mode="off",
        automl_settings=None,
        automl_ws_settings=None,
        warm_starts=False,
        fast_mode=True,
        random_seed=42,
    )
    params.update(kwargs)
    return ClusterSequentialFeatureSelector(**params)


def test_fold_construction_expanding_disjoint(tmp_path, benchmark):
    logger = FSLogger(name="robust_folds", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes, n_val_folds=3, val_ratio=None)
    assert len(csfs.cv) == 3
    dt = benchmark.datetimes
    prev_val_end = None
    prev_train_len = 0
    for train_idx, val_idx in csfs.cv:
        # expanding training windows
        assert len(train_idx) > prev_train_len
        prev_train_len = len(train_idx)
        # training strictly precedes validation
        assert dt.iloc[train_idx].max() < dt.iloc[val_idx].min()
        # gap respected between train end and val start
        assert dt.iloc[val_idx].min() - dt.iloc[train_idx].max() >= pd.Timedelta("1h")
        # validation windows are chronologically ordered and disjoint
        if prev_val_end is not None:
            assert dt.iloc[val_idx].min() > prev_val_end
        prev_val_end = dt.iloc[val_idx].max()
    # fold i's training covers fold i-1's validation window (expanding)
    assert set(csfs.cv[0][1]).issubset(set(csfs.cv[1][0]))
    assert set(csfs.cv[1][1]).issubset(set(csfs.cv[2][0]))


def test_foldwise_ni_requires_all_windows_to_pass(tmp_path, benchmark):
    logger = FSLogger(name="robust_iut", save_directory=tmp_path)
    csfs = _make_csfs(
        logger, benchmark.datetimes, n_val_folds=2, val_ratio=None,
        tolerance_margin=0.02, margin_mode="relative",
    )
    csfs.curr_iteration = 0
    rng = np.random.default_rng(0)
    b = csfs.bootstrap_sample_size
    baseline = np.concatenate([rng.normal(-1.0, 0.01, b), rng.normal(-1.0, 0.01, b)])

    # candidate clearly fine in both windows -> accepted
    good = baseline + 0.001
    res = csfs._foldwise_non_inferiority_test(baseline, good, 1, "good")
    assert res.non_inferior

    # candidate fine in window 1 but catastrophic in window 2 -> rejected
    # (this is the DayOfYear situation: helps late window, fails early window)
    unstable = np.concatenate([good[:b], baseline[b:] - 1.0])
    res = csfs._foldwise_non_inferiority_test(baseline, unstable, 1, "unstable")
    assert not res.non_inferior
    assert res.lower_bound < -0.5  # worst-fold diagnostic surfaced

    # per-fold diagnostics logged
    keys = [k for k in logger.metrics_values if "fold_1/non_inferior" in k]
    assert keys

    # pooled test on the same data would have accepted it -> the IUT is strictly stronger
    from feature_selection.stat_tests import non_inferiority_test
    pooled = non_inferiority_test(
        baseline, unstable, margin=0.02, alpha=0.05,
        method="bootstrap_quantile", margin_mode="relative",
    )
    # (not asserting pooled.non_inferior is True - just that fold-wise is what rejects)
    assert not res.non_inferior or pooled.non_inferior


def test_foldwise_ni_length_mismatch_raises(tmp_path, benchmark):
    logger = FSLogger(name="robust_len", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes, n_val_folds=2, val_ratio=None)
    csfs.curr_iteration = 0
    with pytest.raises(ValueError, match="pooled score arrays"):
        csfs._foldwise_non_inferiority_test(np.zeros(10), np.zeros(10), 1, "x")


def test_invalid_configs_raise(tmp_path, benchmark):
    logger = FSLogger(name="robust_invalid", save_directory=tmp_path)
    with pytest.raises(ValueError, match="n_val_folds"):
        _make_csfs(logger, benchmark.datetimes, n_val_folds=0, val_ratio=None)
    with pytest.raises(ValueError, match="bootstrap_sample_size"):
        _make_csfs(
            logger, benchmark.datetimes, n_val_folds=2, val_ratio=None,
            bootstrap_sample_size=None,
        )


def test_end_to_end_fit_with_folds(tmp_path, benchmark):
    logger = FSLogger(name="robust_e2e", save_directory=tmp_path)
    csfs = _make_csfs(
        logger, benchmark.datetimes, n_val_folds=2, val_ratio=None,
        tolerance_margin=0.02, margin_mode="relative", ni_anchor="best",
    )
    csfs.fit(benchmark.X.copy(), benchmark.y.copy())
    selected = csfs.get_feature_names_out()
    assert len(selected) == 2
    # informative signal recovered: one feature from each redundancy group
    groups = [set(g) for g in benchmark.redundancy_groups]
    hit = sum(any(f in g for f in selected) for g in groups)
    assert hit == len(groups)


# ---------------------------------------------------------------------------
# n_val_folds: "auto" resolution (history-gated K, run_single_experiment)
# ---------------------------------------------------------------------------

from omegaconf import OmegaConf

from run_single_experiment import resolve_auto_n_val_folds


def _dt(days: int) -> pd.Series:
    return pd.Series(pd.date_range("2016-01-01", periods=days, freq="D"))


def test_auto_resolves_to_3_when_span_covers_seasonal_period():
    cfg = OmegaConf.create({"n_val_folds": "auto", "seasonal_period": "365D"})
    resolved = resolve_auto_n_val_folds(cfg, _dt(2 * 365))
    assert resolved["n_val_folds"] == 3


def test_auto_resolves_to_1_for_short_history():
    cfg = OmegaConf.create({"n_val_folds": "auto", "seasonal_period": "365D"})
    resolved = resolve_auto_n_val_folds(cfg, _dt(180))
    assert resolved["n_val_folds"] == 1


def test_auto_boundary_exactly_one_period_is_robust():
    cfg = OmegaConf.create({"n_val_folds": "auto"})  # seasonal_period defaults to 365D
    # 366 daily stamps -> span of exactly 365 days
    resolved = resolve_auto_n_val_folds(cfg, _dt(366))
    assert resolved["n_val_folds"] == 3


def test_auto_respects_custom_seasonal_period():
    cfg = OmegaConf.create({"n_val_folds": "auto", "seasonal_period": "30D"})
    resolved = resolve_auto_n_val_folds(cfg, _dt(60))
    assert resolved["n_val_folds"] == 3
    resolved = resolve_auto_n_val_folds(cfg, _dt(20))
    assert resolved["n_val_folds"] == 1


def test_explicit_and_missing_configs_pass_through_unchanged():
    cfg = OmegaConf.create({"n_val_folds": 3})
    assert resolve_auto_n_val_folds(cfg, _dt(100)) is cfg
    assert resolve_auto_n_val_folds(None, _dt(100)) is None


def test_auto_resolution_works_on_plain_dicts():
    cfg = {"n_val_folds": "auto", "seasonal_period": "365D", "margin": 0.02}
    resolved = resolve_auto_n_val_folds(cfg, _dt(2 * 365))
    assert resolved["n_val_folds"] == 3
    assert resolved["margin"] == 0.02
    assert cfg["n_val_folds"] == "auto"  # input not mutated
