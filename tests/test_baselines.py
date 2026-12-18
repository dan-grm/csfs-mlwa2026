"""Tests for the literature baseline selectors (MRMR, Boruta, PowerSHAP, stability)."""

import numpy as np
import pytest

from data.benchmarks import (
    make_correlated_clusters_benchmark,
    make_friedman1_benchmark,
    selection_scores,
)
from feature_selection.baselines import (
    BorutaSelector,
    MRMRSelector,
    PowerSHAPSelector,
    StabilitySelector,
)
from feature_selection.feature_selection import get_feature_selector


@pytest.fixture(scope="module")
def friedman1():
    return make_friedman1_benchmark(n_samples=1000, n_noise_features=10, random_seed=5)


@pytest.fixture(scope="module")
def correlated():
    return make_correlated_clusters_benchmark(
        n_samples=1000,
        n_informative=4,
        n_copies_per_informative=3,
        n_noise_features=8,
        random_seed=5,
    )


def _scores(selector, benchmark):
    selector.fit(benchmark.X, benchmark.y.values)
    return selection_scores(
        selector.get_support(),
        benchmark.relevant_features,
        benchmark.feature_names,
        benchmark.redundancy_groups,
    )


def test_mrmr_recovers_friedman1(friedman1):
    scores = _scores(MRMRSelector(5, relevance="mi", random_seed=0), friedman1)
    assert scores["recall"] >= 0.8


def test_mrmr_avoids_redundant_clusters(correlated):
    scores = _scores(MRMRSelector(4, relevance="mi", random_seed=0), correlated)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["redundant_picks"] == 0.0


def test_boruta_recovers_friedman1(friedman1):
    selector = BorutaSelector(
        n_features_to_select=5, max_iter=50, random_seed=0, n_jobs=2
    )
    scores = _scores(selector, friedman1)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    # diagnostics are exposed
    assert selector.support_mask_.sum() >= 5
    assert len(selector.ranking_) == len(friedman1.feature_names)


def test_boruta_confirmed_only_mode(friedman1):
    selector = BorutaSelector(
        n_features_to_select=None, max_iter=50, random_seed=0, n_jobs=2
    )
    selector.fit(friedman1.X, friedman1.y.values)
    confirmed = set(selector.get_support())
    # All-relevant mode must confirm the informative features
    assert set(friedman1.relevant_features).issubset(confirmed)


def test_powershap_recovers_friedman1(friedman1):
    selector = PowerSHAPSelector(
        estimator_name="lgbm",
        power_iterations=8,
        n_features_to_select=5,
        random_seed=0,
        n_jobs=2,
    )
    scores = _scores(selector, friedman1)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    # Informative features must have smaller p-values than the noise features
    p = selector.p_values_
    assert p[friedman1.relevant_features].max() < p[
        [f for f in friedman1.feature_names if f.startswith("noise")]
    ].min()


def test_stability_lasso_recovers_friedman1(friedman1):
    selector = StabilitySelector(
        n_features_to_select=5,
        base_method="lasso",
        n_subsamples=30,
        random_seed=0,
        n_jobs=2,
    )
    scores = _scores(selector, friedman1)
    # Lasso is linear; the purely quadratic feature (inf_2) may be missed
    assert scores["recall"] >= 0.8
    freqs = selector.selection_frequencies_
    assert (0 <= freqs).all() and (freqs <= 1).all()


def test_importance_baselines_pick_redundant_copies(correlated):
    """
    Documents the motivation for CSFS: importance-based selectors distribute their
    budget over redundant copies of the same cluster instead of covering all clusters.
    """
    boruta_scores = _scores(
        BorutaSelector(n_features_to_select=4, max_iter=50, random_seed=0, n_jobs=2),
        correlated,
    )
    assert boruta_scores["redundant_picks"] > 0
    assert boruta_scores["recall"] < 1.0


def test_selectors_api_contract(friedman1):
    selector = MRMRSelector(3, relevance="f")
    with pytest.raises(RuntimeError):
        selector.get_support()
    with pytest.raises(RuntimeError):
        selector.transform(friedman1.X)
    selector.fit(friedman1.X, friedman1.y.values)
    transformed = selector.transform(friedman1.X)
    assert list(transformed.columns) == selector.get_support()
    assert selector.get_feature_names_out() == selector.get_support()

    with pytest.raises(ValueError):
        MRMRSelector(0).fit(friedman1.X, friedman1.y.values)
    with pytest.raises(ValueError):
        MRMRSelector(10_000).fit(friedman1.X, friedman1.y.values)
    with pytest.raises(ValueError):
        MRMRSelector(3, relevance="unknown").fit(friedman1.X, friedman1.y.values)
    with pytest.raises(ValueError):
        StabilitySelector(3, base_method="unknown").fit(
            friedman1.X, friedman1.y.values
        )
    with pytest.raises(ValueError):
        PowerSHAPSelector(estimator_name="mlp").fit(friedman1.X, friedman1.y.values)


def test_get_feature_selector_wiring():
    base_config = {
        "n_features_to_select": 3,
        "random_seed": 42,
        "n_jobs": 1,
        "estimator_name": "lgbm",
    }
    selector = get_feature_selector(None, {**base_config, "fs_method": "mrmr"})
    assert isinstance(selector, MRMRSelector)
    assert selector.n_features_to_select == 3

    selector = get_feature_selector(None, {**base_config, "fs_method": "boruta"})
    assert isinstance(selector, BorutaSelector)
    assert selector.random_seed == 42

    selector = get_feature_selector(None, {**base_config, "fs_method": "powershap"})
    assert isinstance(selector, PowerSHAPSelector)
    assert selector.estimator_name == "lgbm"

    # Non-tree models fall back to lgbm for SHAP computation
    selector = get_feature_selector(
        None, {**base_config, "fs_method": "powershap", "estimator_name": "mlp"}
    )
    assert selector.estimator_name == "lgbm"

    selector = get_feature_selector(
        None,
        {
            **base_config,
            "fs_method": "stability",
            "baseline_config": {"base_method": "rf", "n_subsamples": 10},
        },
    )
    assert isinstance(selector, StabilitySelector)
    assert selector.base_method == "rf"
    assert selector.n_subsamples == 10


# --- Column-order invariance and recovery (issue 16: stability-selection fix) ---


@pytest.fixture(scope="module")
def many_informative():
    """20 features, 15 informative: a weakly regularized Lasso selects most of them."""
    import pandas as pd
    from sklearn.datasets import make_regression

    X, y = make_regression(
        n_samples=600, n_features=20, n_informative=15, noise=5.0, random_state=0
    )
    X = pd.DataFrame(X, columns=[f"x{i:02d}" for i in range(X.shape[1])])
    return X, y


def _shuffled_columns(X, seed=1):
    rng = np.random.default_rng(seed)
    return X.iloc[:, rng.permutation(X.shape[1])]


@pytest.mark.parametrize(
    "make_selector",
    [
        pytest.param(
            lambda: StabilitySelector(5, base_method="lasso", random_seed=0),
            id="stability",
        ),
        pytest.param(lambda: MRMRSelector(5, relevance="mi", random_seed=0), id="mrmr"),
    ],
)
def test_selection_invariant_to_column_order(many_informative, make_selector):
    X, y = many_informative
    original = set(make_selector().fit(X, y).get_support())
    shuffled = set(make_selector().fit(_shuffled_columns(X), y).get_support())
    assert original == shuffled


def test_stability_ranks_informative_above_noise():
    import pandas as pd

    rng = np.random.default_rng(3)
    n, n_inf, n_noise = 800, 6, 14
    X_inf = rng.standard_normal((n, n_inf))
    coef = np.array([3.0, 2.5, 2.0, 1.5, 1.0, 0.8])
    y = X_inf @ coef + rng.standard_normal(n)
    X_noise = rng.standard_normal((n, n_noise))
    # Interleave so informative features are not the leading columns
    columns = {}
    for i in range(n_noise):
        columns[f"noise{i:02d}"] = X_noise[:, i]
        if i < n_inf:
            columns[f"inf{i}"] = X_inf[:, i]
    X = pd.DataFrame(columns)
    informative = [f"inf{i}" for i in range(n_inf)]
    noise = [f"noise{i:02d}" for i in range(n_noise)]

    selector = StabilitySelector(n_inf, base_method="lasso", random_seed=0).fit(X, y)
    assert set(selector.get_support()) == set(informative)
    # Rank: every informative feature strictly before every noise feature
    order = selector.ranking_
    assert max(order.index(f) for f in informative) < min(order.index(f) for f in noise)
    # Stability path diagnostics are exposed
    assert selector.stability_path_.shape == (X.shape[1], len(selector.lambdas_))
    assert np.all(np.diff(selector.lambdas_) < 0)
