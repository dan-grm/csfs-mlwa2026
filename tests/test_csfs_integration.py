"""End-to-end smoke tests for CSFS on a synthetic benchmark with known ground truth."""

import numpy as np
import pandas as pd
import pytest

from config.constants import Constants
from data.benchmarks import make_correlated_clusters_benchmark, selection_scores
from feature_selection.feature_selection import (
    ClusterSequentialFeatureSelector,
    get_feature_selector,
)
from training.logging import FSLogger


@pytest.fixture
def benchmark():
    return make_correlated_clusters_benchmark(
        n_samples=400,
        n_informative=2,
        n_copies_per_informative=2,
        n_noise_features=3,
        copy_noise=0.05,
        target_noise=0.2,
        random_seed=7,
    )


def _make_csfs(logger, datetimes, ni_test_method="bootstrap_quantile", **kwargs):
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
        ni_test_method=ni_test_method,
    )
    params.update(kwargs)
    return ClusterSequentialFeatureSelector(**params)


@pytest.mark.parametrize("ni_test_method", ["bootstrap_quantile", "t_test", "wilcoxon"])
def test_csfs_selects_informative_features(tmp_path, benchmark, ni_test_method):
    logger = FSLogger(name=f"csfs_test_{ni_test_method}", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes, ni_test_method=ni_test_method)
    csfs.fit(benchmark.X.copy(), benchmark.y.values.copy())

    selected = csfs.get_feature_names_out()
    assert len(selected) == 2

    scores = selection_scores(
        selected_features=selected,
        relevant_features=benchmark.relevant_features,
        all_features=benchmark.feature_names,
        redundancy_groups=benchmark.redundancy_groups,
    )
    # Both informative clusters must be recovered without picking noise features
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0

    # Non-inferiority diagnostics must have been logged
    ni_keys = [k for k in logger.metrics_values if k.startswith("non_inferiority/")]
    assert any(k.endswith("/p_value") for k in ni_keys)
    assert any(k.endswith("/non_inferior") for k in ni_keys)
    assert any(k.endswith("/alpha") for k in ni_keys)

    # transform keeps only the selected columns
    transformed = csfs.transform(benchmark.X)
    assert set(transformed.columns) == set(selected)


def test_csfs_with_bonferroni_and_relative_margin(tmp_path, benchmark):
    logger = FSLogger(name="csfs_test_bonferroni", save_directory=tmp_path)
    csfs = _make_csfs(
        logger,
        benchmark.datetimes,
        ni_test_method="t_test",
        margin_mode="relative",
        tolerance_margin=0.02,
        alpha_adjustment="bonferroni",
    )
    csfs.fit(benchmark.X.copy(), benchmark.y.values.copy())
    assert len(csfs.get_feature_names_out()) == 2

    # Logged alpha must be smaller than the nominal one due to Bonferroni adjustment
    alphas = [
        v
        for k, values in logger.metrics_values.items()
        if k.startswith("non_inferiority/") and k.endswith("/alpha")
        for v in values
    ]
    assert all(a < 0.05 for a in alphas)


def test_get_feature_selector_backward_compatible_config(tmp_path, benchmark):
    """Configs without a non_inferiority block must still work (old behavior)."""
    logger = FSLogger(name="csfs_test_compat", save_directory=tmp_path)
    config = {
        "fs_method": "CSFS",
        "estimator_name": "lgbm",
        "fixed_features": [],
        "direction": "backward",
        "metrics": Constants.METRICS,
        "aggregation_mode": "median",
        "task": "regression",
        "val_ratio": 0.3,
        "gap": pd.Timedelta("1h"),
        "datetimes": benchmark.datetimes,
        "bootstrap_sample_size": 30,
        "n_features_to_select": 2,
        "verbose": 1,
        "hpo_mode": "off",
        "automl_settings": None,
        "automl_ws_settings": None,
        "automl_log_dir": None,
        "warm_starts": False,
        "random_seed": 42,
        "scoring": "neg_rmse",
        "fast_mode": True,
        "early_stopping": False,
        "clustering_config": {
            "clustering_method": "hierarchical",
            "distance": "pearson",
            "linkage_method": "average",
            "group_size": 2,
        },
        "resume_at_iteration": None,
        # note: no "non_inferiority_config" key
    }
    selector = get_feature_selector(logger, config)
    assert selector.ni_test_method == "bootstrap_quantile"
    assert selector.tolerance_margin == 0.0
    assert selector.beta == 0.05
    assert selector.margin_mode == "absolute"
    assert selector.alpha_adjustment == "none"


def test_csfs_invalid_ni_config(tmp_path, benchmark):
    logger = FSLogger(name="csfs_test_invalid", save_directory=tmp_path)
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, ni_test_method="unknown")
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, tolerance_margin=-1.0)
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, beta=1.5)
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, margin_mode="weird")
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, alpha_adjustment="weird")
    with pytest.raises(ValueError):
        _make_csfs(logger, benchmark.datetimes, ni_anchor="weird")


@pytest.mark.parametrize("ni_anchor", ["moving", "original", "best"])
def test_csfs_ni_anchor_modes(tmp_path, benchmark, ni_anchor):
    """Each anchor mode selects validly; 'moving' keeps no anchor, while 'original'
    and 'best' maintain one, and 'best' only ever ratchets the anchor upward."""
    logger = FSLogger(name=f"csfs_test_anchor_{ni_anchor}", save_directory=tmp_path)
    csfs = _make_csfs(
        logger,
        benchmark.datetimes,
        ni_anchor=ni_anchor,
        tolerance_margin=0.05,
        margin_mode="relative",
    )
    csfs.fit(benchmark.X.copy(), benchmark.y.values.copy())
    assert len(csfs.get_feature_names_out()) == 2

    if ni_anchor == "moving":
        # No fixed anchor is maintained; the test uses the per-iteration baseline.
        assert csfs._anchor_scores is None
        return

    # 'original'/'best' capture the original full-feature baseline as the anchor.
    assert csfs._anchor_scores is not None
    original_baseline = logger.fetch_values("validation/0/baseline/neg_rmse")
    anchor_agg = csfs._aggregate(csfs._anchor_scores)
    if ni_anchor == "original":
        # Static: the anchor never moves off the original full-feature baseline.
        np.testing.assert_allclose(csfs._anchor_scores, original_baseline)
    else:  # best: high-water mark never drops below the original baseline
        assert anchor_agg >= csfs._aggregate(original_baseline) - 1e-9


def test_update_anchor_keeps_prior_anchor_when_baseline_missing(tmp_path, benchmark):
    """A missing iteration baseline (None, e.g. an end-of-run edge state) must not
    crash _update_anchor; the previously captured anchor is retained."""
    logger = FSLogger(name="csfs_test_anchor_none", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes, ni_anchor="best")
    prior = np.array([0.1, 0.2, 0.3])
    csfs._anchor_scores = prior
    csfs.scoring = "neg_rmse"
    csfs.curr_iteration = 99  # an iteration with no logged baseline
    csfs._update_anchor()  # must be a no-op, not raise on np.median(None)
    np.testing.assert_array_equal(csfs._anchor_scores, prior)


def test_csfs_collapse_tier_selects_correctly_with_fewer_iterations(tmp_path):
    """
    With mutually redundant clusters of size k, the collapse tier must recover the
    same (correct) selection in fewer iterations than the per-feature fallback,
    which needs k-1 iterations per cluster.

    Note: a non-zero NI margin is required for the collapse (and feature-level) tests
    to pass at all here, because keeping a single representative of k noisy copies
    loses the (small) noise-averaging benefit of the full cluster.
    """
    benchmark = make_correlated_clusters_benchmark(
        n_samples=400,
        n_informative=2,
        n_copies_per_informative=4,
        n_noise_features=3,
        copy_noise=0.05,
        target_noise=0.2,
        random_seed=7,
    )

    n_iterations = {}
    for collapse in [False, True]:
        logger = FSLogger(name=f"csfs_test_collapse_{collapse}", save_directory=tmp_path)
        csfs = _make_csfs(
            logger,
            benchmark.datetimes,
            collapse_redundant_clusters=collapse,
            tolerance_margin=0.05,
            margin_mode="relative",
            # group_size 4 -> k=3 clusters: the two intact 4-copy groups + the noise group
            clustering_config={
                "clustering_method": "hierarchical",
                "distance": "pearson",
                "linkage_method": "average",
                "group_size": 4,
            },
        )
        csfs.fit(benchmark.X.copy(), benchmark.y.values.copy())

        selected = csfs.get_feature_names_out()
        scores = selection_scores(
            selected_features=selected,
            relevant_features=benchmark.relevant_features,
            all_features=benchmark.feature_names,
            redundancy_groups=benchmark.redundancy_groups,
        )
        assert len(selected) == 2
        assert scores["precision"] == 1.0
        assert scores["recall"] == 1.0
        n_iterations[collapse] = csfs.curr_iteration + 1

        if collapse:
            # Collapse diagnostics must have been logged
            assert "collapse_level_iteration" in logger.metrics_values
            assert "collapse_remainder_cluster_id" in logger.metrics_values

    # Each of the two redundant clusters (4 copies) collapses in one iteration instead
    # of three feature-level iterations
    assert n_iterations[True] < n_iterations[False]


def test_cluster_representative_is_medoid(tmp_path, benchmark):
    logger = FSLogger(name="csfs_test_medoid", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes, collapse_redundant_clusters=True)

    rng = np.random.default_rng(0)
    z = rng.standard_normal(500)
    X = pd.DataFrame(
        {
            "a": z + 0.05 * rng.standard_normal(500),
            "b": z + 0.3 * rng.standard_normal(500),
            "c": z + 0.3 * rng.standard_normal(500),
        }
    )
    y = z
    # 'a' is the cleanest copy of the latent signal -> highest mean correlation
    assert csfs._cluster_representative(X, y, ["a", "b", "c"]) == "a"

    # Two-feature cluster: tie on centrality, broken by correlation with y
    X2 = pd.DataFrame(
        {
            "noisy": z + 1.0 * rng.standard_normal(500),
            "clean": z + 0.05 * rng.standard_normal(500),
        }
    )
    assert csfs._cluster_representative(X2, y, ["noisy", "clean"]) == "clean"


def test_csfs_collapse_invalid_configs(tmp_path, benchmark):
    logger = FSLogger(name="csfs_test_collapse_invalid", save_directory=tmp_path)
    with pytest.raises(ValueError, match="backward"):
        _make_csfs(
            logger,
            benchmark.datetimes,
            collapse_redundant_clusters=True,
            direction="forward",
        )
    with pytest.raises(ValueError, match="resume_at_iteration"):
        _make_csfs(
            logger,
            benchmark.datetimes,
            collapse_redundant_clusters=True,
            resume_at_iteration=2,
        )


def test_selected_features_beat_noise_downstream(tmp_path, benchmark):
    """Sanity check: CSFS-selected features yield a usable downstream model."""
    from lightgbm import LGBMRegressor

    logger = FSLogger(name="csfs_test_downstream", save_directory=tmp_path)
    csfs = _make_csfs(logger, benchmark.datetimes)
    csfs.fit(benchmark.X.copy(), benchmark.y.values.copy())
    selected = csfs.get_feature_names_out()

    n_train = 300
    model = LGBMRegressor(verbose=-1)
    model.fit(benchmark.X.iloc[:n_train][selected], benchmark.y.iloc[:n_train])
    preds = model.predict(benchmark.X.iloc[n_train:][selected])
    rmse = float(np.sqrt(np.mean((preds - benchmark.y.iloc[n_train:].values) ** 2)))
    assert rmse < float(np.std(benchmark.y.values))
