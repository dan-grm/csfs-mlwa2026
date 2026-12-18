"""Tests for the benchmark-study additions: correlated_clusters variants, the linear
eval estimator, and the parallel sweep driver's run expansion."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_fs_benchmark_grid as grid
from data.benchmarks import get_benchmark
from models.models import get_sklearn_estim


# ---------------------------------------------------------------------------
# correlated_clusters_k* registry variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 4, 8])
def test_correlated_clusters_variants(k):
    name = f"correlated_clusters_k{k}"
    b = get_benchmark(name, n_samples=300, random_seed=0)
    assert b.name == name
    # 4 informative clusters, each with exactly k copies
    assert len(b.redundancy_groups) == 4
    assert all(len(group) == k for group in b.redundancy_groups)
    # total features = 4*k copies + 8 noise
    assert b.X.shape == (300, 4 * k + 8)


# ---------------------------------------------------------------------------
# linear eval estimator
# ---------------------------------------------------------------------------


def test_linear_regressor_fits_and_predicts():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((200, 4)), columns=list("abcd"))
    y = 2 * X["a"] - X["b"] + 0.1 * rng.standard_normal(200)
    est = get_sklearn_estim("linear", "regression", None)
    est.fit(X, y)
    pred = est.predict(X)
    assert pred.shape == (200,)
    # A linear model must recover this linear signal well
    ss_res = float(np.sum((pred - y.to_numpy()) ** 2))
    ss_tot = float(np.sum((y.to_numpy() - y.mean()) ** 2))
    assert 1 - ss_res / ss_tot > 0.9


def test_linear_classifier_fits_and_predicts():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.standard_normal((200, 3)), columns=list("xyz"))
    y = (X["x"] + X["y"] > 0).astype(int)
    est = get_sklearn_estim("linear", "classification", None)
    est.fit(X, y)
    pred = est.predict(X)
    assert pred.shape == (200,)
    assert set(np.unique(pred)).issubset({0, 1})
    assert (pred == y.to_numpy()).mean() > 0.85


# ---------------------------------------------------------------------------
# sweep driver: build_runs expansion
# ---------------------------------------------------------------------------


@pytest.fixture
def spec():
    return {
        "results_dir": "ignored",
        "eval_models": ["lgbm", "linear"],
        "model": "lgbm",
        "seeds": [1, 2],
        "datasets": [
            {"name": "friedman1", "task": "regression", "n_features": 5},
            {"name": "eye_movements", "task": "classification", "n_features": 0.25,
             "max_rows": 50000, "seeds": [7]},
        ],
        "configs": [
            {"name": "csfs", "fs_method": "CSFS", "args": {"clustering-method": "singletons"}},
            {"name": "boruta", "fs_method": "boruta", "tasks": ["regression"], "args": {}},
            {"name": "collapse", "fs_method": "CSFS",
             "args": {"clustering-method": "hierarchical", "clustering-distance": "pearson",
                      "clustering-linkage": "average", "clustering-group-size": 3,
                      "collapse-redundant": True, "ni-margin": 0.05}},
        ],
    }


def test_build_runs_expansion_and_task_filter(spec):
    runs = grid.build_runs(spec, Path("/tmp/res"))
    # friedman1: 2 seeds x 3 configs = 6 ; eye_movements: 1 seed x 2 configs (boruta excluded) = 2
    assert len(runs) == 8
    by_dataset = {}
    for r in runs:
        by_dataset.setdefault(r.dataset, set()).add(r.config_name)
    assert "boruta" in by_dataset["friedman1"]
    assert "boruta" not in by_dataset["eye_movements"]  # regression-only filtered out


def test_build_runs_command_details(spec):
    runs = grid.build_runs(spec, Path("/tmp/res"))
    by_key = {r.key: r for r in runs}

    # store_true flag is emitted bare; eval-models joined; output path well-formed
    collapse = by_key["friedman1/collapse/seed1"]
    assert "--collapse-redundant" in collapse.cmd
    i = collapse.cmd.index("--collapse-redundant")
    # the next token must be another flag, not "True"
    assert collapse.cmd[i + 1].startswith("--")
    assert "lgbm,linear" in collapse.cmd
    assert collapse.output == Path("/tmp/res/friedman1/collapse/seed1.json")

    # fractional n_features passes through verbatim; max_rows emitted for capped dataset
    eye = by_key["eye_movements/csfs/seed7"]
    assert "--n-features" in eye.cmd and "0.25" in eye.cmd
    assert "--max-rows" in eye.cmd and "50000" in eye.cmd

    # friedman1 (no cap) must NOT carry --max-rows
    fried = by_key["friedman1/csfs/seed1"]
    assert "--max-rows" not in fried.cmd


def test_build_runs_rejects_duplicate_keys(spec):
    spec["configs"].append(dict(spec["configs"][0]))  # duplicate 'csfs'
    with pytest.raises(ValueError, match="Duplicate run key"):
        grid.build_runs(spec, Path("/tmp/res"))


def test_config_n_features_overrides_dataset(spec):
    """An arm-level n_features (e.g. an early-stopping floor) beats the dataset's budget."""
    spec["configs"].append(
        {"name": "adaptive", "fs_method": "CSFS", "n_features": 2,
         "args": {"clustering-method": "singletons", "early-stopping": True}}
    )
    by_key = {r.key: r for r in grid.build_runs(spec, Path("/tmp/res"))}
    assert by_key["eye_movements/adaptive/seed7"].spec.n_features_to_select == 2
    assert by_key["friedman1/adaptive/seed1"].spec.n_features_to_select == 2
    # arms without the key keep the dataset's budget
    assert by_key["eye_movements/csfs/seed7"].spec.n_features_to_select == 0.25


def test_config_n_features_conflicts_with_budget_sweep(spec):
    spec["budgets"] = [0.1, 0.5]
    spec["configs"][0]["n_features"] = 2
    with pytest.raises(ValueError, match="budget sweep"):
        grid.build_runs(spec, Path("/tmp/res"))


def _parse_runner_argv(cmd):
    """Parse a Run's argv with run_fs_benchmark's own parser."""
    import sys as _sys

    import run_fs_benchmark

    old = _sys.argv
    _sys.argv = ["run_fs_benchmark.py", *cmd[2:]]
    try:
        return run_fs_benchmark.parse_args()
    finally:
        _sys.argv = old


def test_run_spec_round_trips_through_the_cli(spec):
    """
    Every command the grid emits must parse back into the spec it came from.

    This is the property that keeps the two pipelines from drifting: the grid
    serialises a spec, run_fs_benchmark parses it, and both sides agree.
    """
    from feature_selection.spec import FeatureSelectionSpec

    runs = grid.build_runs(spec, Path("/tmp/res"))
    assert runs
    for run in runs:
        reparsed = FeatureSelectionSpec.from_cli(_parse_runner_argv(run.cmd))
        assert reparsed == run.spec, run.key


def test_runs_expose_a_spec_not_just_argv(spec):
    """Assertions can be made about configuration rather than about strings."""
    by_key = {r.key: r for r in grid.build_runs(spec, Path("/tmp/res"))}
    collapse = by_key["friedman1/collapse/seed1"]
    assert collapse.spec.collapse_redundant_clusters is True
    assert collapse.spec.fs_method == "CSFS"
    assert collapse.spec.random_seed == 1

    eye = by_key["eye_movements/csfs/seed7"]
    assert eye.spec.n_features_to_select == 0.25
    assert eye.spec.random_seed == 7
