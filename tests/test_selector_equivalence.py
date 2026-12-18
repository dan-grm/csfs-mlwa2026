"""
Characterization test for build_selector.

The fixture was generated from the pre-refactor get_feature_selector (commit
bac6f73, before build_selector existed) and pins the state of every selector it
could construct. Its job is to catch a mistranscribed default in
FeatureSelectionSpec: those would otherwise change what an experiment does
without changing any test.

Regenerate ONLY when a selector's constructor genuinely changes, and say so in
the commit message.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.constants import Constants
from feature_selection.feature_selection import build_selector, get_feature_selector
from feature_selection.spec import (
    BaselineSpec,
    ClusteringSpec,
    FeatureSelectionSpec,
    FSRunContext,
    NonInferioritySpec,
)
from training.logging import FSLogger

FIXTURE = Path(__file__).parent / "fixtures" / "selector_state_baseline.json"
_ADDR = re.compile(r"0x[0-9a-fA-F]+")

DATETIMES = pd.Series(pd.date_range("2020-01-01", periods=60, freq="h"))
HIERARCHICAL = {
    "clustering_method": "hierarchical",
    "distance": "pearson",
    "linkage_method": "average",
    "group_size": 3,
    "edge_threshold": None,
    "resolution": None,
    "distance_sample_size": None,
}


def normalise(value):
    """Comparable form: dict order, callable identity and addresses do not matter."""
    if isinstance(value, dict):
        return {k: normalise(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [normalise(v) for v in value]
    if isinstance(value, np.ndarray):
        return normalise(value.tolist())
    if callable(value) and hasattr(value, "__qualname__"):
        return f"<callable {getattr(value, '__module__', '?')}.{value.__qualname__}>"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _ADDR.sub("0xADDR", repr(value))


def base(**overrides) -> dict:
    config = dict(
        fs_method="CSFS",
        estimator_name="lgbm",
        fixed_features=[],
        direction="backward",
        metrics=Constants.METRICS,
        aggregation_mode="median",
        task="regression",
        val_ratio=0.333333,
        gap=pd.Timedelta("1D"),
        datetimes=DATETIMES,
        bootstrap_sample_size=100,
        n_features_to_select=4,
        verbose=1,
        hpo_mode="off",
        automl_settings=None,
        automl_ws_settings=None,
        automl_log_dir=None,
        warm_starts=False,
        random_seed=42,
        scoring="neg_rmse",
        fast_mode=True,
        early_stopping=False,
        collapse_redundant_clusters=False,
        clustering_config=dict(HIERARCHICAL),
        resume_at_iteration=None,
        n_jobs=1,
    )
    config.update(overrides)
    return config


CASES = {
    "csfs_quality": base(non_inferiority_config={"test": "bootstrap_quantile"}),
    "csfs_balanced": base(
        non_inferiority_config={
            "test": "bootstrap_quantile",
            "margin": 0.02,
            "margin_mode": "relative",
            "anchor": "best",
            "alpha": 0.05,
            "alpha_adjustment": "none",
        }
    ),
    "csfs_fast": base(
        non_inferiority_config={
            "test": "bootstrap_quantile",
            "margin": 0.05,
            "margin_mode": "relative",
        },
        collapse_redundant_clusters=True,
    ),
    "csfs_no_ni_block": base(),
    "csfs_robust_k3": base(non_inferiority_config={"n_val_folds": 3}),
    "csfs_early_stop": base(early_stopping=True),
    "csfs_wilcoxon_bonferroni": base(
        non_inferiority_config={
            "test": "wilcoxon",
            "alpha_adjustment": "bonferroni",
            "anchor": "original",
        }
    ),
    "sfs": base(fs_method="SFS", clustering_config=None),
    "sfs_hpo_on": base(
        fs_method="SFS",
        clustering_config=None,
        hpo_mode="on",
        automl_settings={"time_budget": 5},
    ),
    "mrmr": base(fs_method="mrmr", baseline_config={"relevance": "mi"}),
    "mrmr_f": base(fs_method="mrmr", baseline_config={"relevance": "f"}),
    "boruta": base(fs_method="boruta"),
    "boruta_tuned": base(
        fs_method="boruta",
        baseline_config={"max_iter": 50, "alpha": 0.1, "max_depth": 5},
    ),
    "powershap": base(fs_method="powershap"),
    "powershap_mlp_fallback": base(fs_method="powershap", estimator_name="mlp"),
    "stability": base(fs_method="stability", baseline_config={"base_method": "lasso"}),
    "stability_rf": base(
        fs_method="stability",
        baseline_config={"base_method": "rf", "n_subsamples": 20, "sample_fraction": 0.7},
    ),
    "f_value": base(fs_method="f_value"),
    "mutual_info": base(fs_method="mutual_info"),
    "f_value_clf": base(
        fs_method="f_value", task="classification", metrics=Constants.CLF_METRICS
    ),
    "mutual_info_clf": base(
        fs_method="mutual_info", task="classification", metrics=Constants.CLF_METRICS
    ),
    # A four-key dict: the baselines never required the rest.
    "baselines_minimal_dict": {
        "fs_method": "mrmr",
        "n_features_to_select": 3,
        "random_seed": 42,
        "n_jobs": 1,
        "estimator_name": "lgbm",
    },
}

EXPECTED = json.loads(FIXTURE.read_text())


def state_of(selector) -> dict:
    return {k: normalise(v) for k, v in vars(selector).items() if k != "logger"}


@pytest.mark.parametrize("name", sorted(CASES))
def test_selector_state_matches_pre_refactor_baseline(name, tmp_path):
    logger = FSLogger(name="equiv", save_directory=tmp_path)
    selector = get_feature_selector(logger, CASES[name])
    expected = EXPECTED[name]
    assert type(selector).__name__ == expected["type"]
    assert state_of(selector) == expected["state"]


def test_fixture_covers_every_case():
    assert set(EXPECTED) == set(CASES)


def test_spec_path_and_dict_path_agree(tmp_path):
    """The adapter is a pure translation: both entry points build the same selector."""
    logger = FSLogger(name="equiv_spec", save_directory=tmp_path)
    spec = FeatureSelectionSpec(
        fs_method="CSFS",
        estimator_name="lgbm",
        n_features_to_select=4,
        direction="backward",
        clustering=ClusteringSpec(**HIERARCHICAL),
        non_inferiority=NonInferioritySpec(
            margin=0.02, margin_mode="relative", anchor="best"
        ),
        baseline=BaselineSpec(),
    )
    context = FSRunContext(
        datetimes=DATETIMES, metrics=Constants.METRICS, task="regression"
    )
    from_spec = build_selector(spec, context, logger=logger)
    from_dict = get_feature_selector(logger, CASES["csfs_balanced"])
    assert state_of(from_spec) == state_of(from_dict)


def test_build_selector_rejects_unresolved_auto_folds(tmp_path):
    spec = FeatureSelectionSpec(
        fs_method="CSFS",
        estimator_name="lgbm",
        n_features_to_select=4,
        direction="backward",
        clustering=ClusteringSpec(**HIERARCHICAL),
        non_inferiority=NonInferioritySpec(n_val_folds="auto"),
    )
    context = FSRunContext(
        datetimes=DATETIMES, metrics=Constants.METRICS, task="regression"
    )
    with pytest.raises(ValueError, match="must be resolved"):
        build_selector(spec, context)


# --------------------------------------------------------------------------
# Step 5: the Hydra path
# --------------------------------------------------------------------------


def hydra_cfg(**fs_overrides):
    """A config shaped like exp_configs/base.yaml with a CSFS experiment on top."""
    from omegaconf import OmegaConf

    feature_selection = {
        "method": "CSFS",
        "direction": "backward",
        "n_features": 4,
        "val_ratio": 0.333333,
        "fast_mode": True,
        "resume_at_iteration": None,
        "early_stopping": False,
        "collapse_redundant": False,
        "clustering": {
            "method": "hierarchical",
            "group_size": 3,
            "distance": "pearson",
            "linkage": "average",
            "edge_threshold": None,
            "resolution": None,
            "distance_sample_size": None,
        },
        "non_inferiority": {
            "test": "bootstrap_quantile",
            "margin": 0.02,
            "margin_mode": "relative",
            "anchor": "best",
            "alpha": 0.05,
            "alpha_adjustment": "none",
            "n_val_folds": 1,
            "seasonal_period": "365D",
        },
    }
    feature_selection.update(fs_overrides)
    return OmegaConf.create(
        {
            "name": "test-run",
            "gap": "1D",
            "n_jobs": 2,
            "random_seed": 42,
            "feature_selection": feature_selection,
            "hpo": {"mode": "per_iteration", "feature_level_mode": "off"},
            "warm_start": {"enabled": False},
            "evaluation": {"n_bootstrap_samples": 100},
            "model": {"name": "lgbm"},
        }
    )


def test_from_hydra_matches_the_legacy_dict(tmp_path):
    """
    What run_single_experiment used to assemble by hand, against what
    from_hydra produces. This is step 5's translation, checked directly.
    """
    cfg = hydra_cfg()
    spec = FeatureSelectionSpec.from_hydra(cfg, cfg.model.name)
    context = FSRunContext(
        datetimes=DATETIMES,
        metrics=Constants.METRICS,
        task="regression",
        automl_settings={"time_budget": 5},
        automl_ws_settings=None,
        automl_log_dir=None,
    )
    logger = FSLogger(name="equiv_hydra", save_directory=tmp_path)

    legacy = base(
        n_jobs=2,
        verbose=3,
        hpo_mode="per_iteration",
        automl_settings={"time_budget": 5},
        non_inferiority_config={
            "test": "bootstrap_quantile",
            "margin": 0.02,
            "margin_mode": "relative",
            "anchor": "best",
            "alpha": 0.05,
            "alpha_adjustment": "none",
            "n_val_folds": 1,
            "seasonal_period": "365D",
        },
    )
    assert state_of(build_selector(spec, context, logger=logger)) == state_of(
        get_feature_selector(logger, legacy)
    )


def test_from_hydra_carries_the_dead_keys_nowhere():
    """n_features and feature_level_hpo_mode are gone; nothing read them."""
    spec = FeatureSelectionSpec.from_hydra(hydra_cfg(), "lgbm")
    assert not hasattr(spec, "n_features")
    assert not hasattr(spec, "feature_level_hpo_mode")
    assert spec.n_features_to_select == 4


def test_validate_experiment_args_still_rejects_hydra_policy():
    """The two rules that stayed behind, because the benchmark study violates them."""
    import run_single_experiment as rse

    with pytest.raises(NotImplementedError):
        rse.validate_experiment_args(hydra_cfg_with_hpo("off"))


def hydra_cfg_with_hpo(mode):
    cfg = hydra_cfg()
    cfg.hpo.mode = mode
    cfg.dataset = {"domain": "wind", "asset_id": "T01", "type": "forecast_available"}
    cfg.evaluation.cv = False
    cfg.evaluation.bootstrapping = True
    return cfg


def test_moved_rules_now_fail_at_spec_construction():
    """The checks removed from validate_experiment_args still fire, one layer down."""
    with pytest.raises(Exception):
        FeatureSelectionSpec.from_hydra(hydra_cfg(direction=None), "lgbm")
    with pytest.raises(Exception):
        FeatureSelectionSpec.from_hydra(hydra_cfg(n_features=0), "lgbm")


def test_benchmark_cli_can_now_build_a_robust_gate(tmp_path):
    """Step 7: K reaches the selector from the benchmark CLI, not just from Hydra."""
    import sys as _sys

    import run_fs_benchmark

    argv = [
        "run_fs_benchmark.py", "--benchmark", "friedman1",
        "--fs-method", "CSFS", "--n-features", "4",
        "--clustering-method", "hierarchical", "--clustering-distance", "pearson",
        "--clustering-linkage", "average", "--clustering-group-size", "3",
        "--ni-n-val-folds", "3",
    ]
    old = _sys.argv
    _sys.argv = argv
    try:
        args = run_fs_benchmark.parse_args()
    finally:
        _sys.argv = old

    spec = FeatureSelectionSpec.from_cli(args)
    assert spec.non_inferiority.n_val_folds == 3

    context = FSRunContext(
        datetimes=DATETIMES, metrics=Constants.METRICS, task="regression"
    )
    selector = build_selector(
        spec, context, logger=FSLogger(name="k3", save_directory=tmp_path)
    )
    assert selector.n_val_folds == 3
