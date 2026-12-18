"""
Unit tests for FeatureSelectionSpec.

Nothing imports the spec yet; these pin its contract before build_selector
starts depending on it (step 4). The defaults table below is the transcription
that makes the refactor behaviour-preserving, so it is asserted explicitly
rather than left implicit.
"""

import sys
from datetime import timedelta

import pandas as pd
import pytest
from pydantic import ValidationError

from feature_selection.spec import (
    BaselineSpec,
    ClusteringSpec,
    FeatureSelectionSpec,
    FSRunContext,
    NonInferioritySpec,
)

HIERARCHICAL = dict(
    clustering_method="hierarchical",
    distance="pearson",
    linkage_method="average",
    group_size=3,
)


def csfs(**overrides) -> FeatureSelectionSpec:
    base = dict(
        fs_method="CSFS",
        estimator_name="lgbm",
        n_features_to_select=4,
        direction="backward",
        clustering=ClusteringSpec(**HIERARCHICAL),
    )
    return FeatureSelectionSpec(**{**base, **overrides})


# --------------------------------------------------------------------------
# Defaults: the values each field has today when a caller omits it
# --------------------------------------------------------------------------


def test_defaults_match_current_effective_values():
    spec = csfs()
    assert spec.scoring == "neg_rmse"
    assert spec.aggregation_mode == "median"
    assert spec.val_ratio == 0.333333
    assert spec.gap == timedelta(days=1)
    assert spec.bootstrap_sample_size == 100
    assert spec.hpo_mode == "off"
    assert spec.warm_starts is False
    assert spec.n_jobs == 1
    assert spec.verbose == 1
    assert spec.random_seed == 42
    assert spec.fast_mode is True
    assert spec.early_stopping is False
    assert spec.collapse_redundant_clusters is False
    assert spec.resume_at_iteration is None
    assert spec.fixed_features == ()


def test_non_inferiority_defaults_match_get_feature_selector():
    """These mirror get_feature_selector's .get(key, default) calls exactly."""
    ni = NonInferioritySpec()
    assert ni.test == "bootstrap_quantile"
    assert ni.margin == 0.0
    assert ni.margin_mode == "absolute"
    assert ni.anchor == "moving"
    assert ni.alpha == 0.05
    assert ni.alpha_adjustment == "none"
    assert ni.n_val_folds == 1


def test_baseline_alpha_is_resolved_per_method():
    """boruta and powershap share the name but not the value."""
    assert BaselineSpec().alpha_for("boruta") == 0.05
    assert BaselineSpec().alpha_for("powershap") == 0.01
    assert BaselineSpec(alpha=0.2).alpha_for("boruta") == 0.2


# --------------------------------------------------------------------------
# Strictness
# --------------------------------------------------------------------------


def test_unknown_field_is_rejected():
    """The two dead keys that motivated this refactor."""
    with pytest.raises(ValidationError):
        csfs(feature_level_hpo_mode="off")
    with pytest.raises(ValidationError):
        csfs(n_features=4)


def test_spec_is_frozen():
    with pytest.raises(ValidationError):
        csfs().fs_method = "SFS"


def test_invalid_enum_value_is_rejected():
    with pytest.raises(ValidationError):
        csfs(fs_method="not_a_method")
    with pytest.raises(ValidationError):
        csfs(estimator_name="not_a_model")


# --------------------------------------------------------------------------
# Per-method compatibility
# --------------------------------------------------------------------------


def test_direction_required_for_sequential_methods():
    with pytest.raises(ValidationError):
        csfs(direction=None)


def test_direction_rejected_for_other_methods():
    with pytest.raises(ValidationError):
        FeatureSelectionSpec(
            fs_method="mrmr",
            estimator_name="lgbm",
            n_features_to_select=3,
            direction="backward",
        )


def test_csfs_requires_clustering_and_others_reject_it():
    with pytest.raises(ValidationError):
        csfs(clustering=None)
    with pytest.raises(ValidationError):
        FeatureSelectionSpec(
            fs_method="mrmr",
            estimator_name="lgbm",
            n_features_to_select=3,
            direction=None,
            clustering=ClusteringSpec(**HIERARCHICAL),
        )


def test_csfs_only_options_rejected_elsewhere():
    for option in ("early_stopping", "collapse_redundant_clusters"):
        with pytest.raises(ValidationError):
            FeatureSelectionSpec(
                fs_method="SFS",
                estimator_name="lgbm",
                n_features_to_select=3,
                direction="backward",
                **{option: True},
            )


def test_filter_methods_reject_hpo():
    for method in ("mutual_info", "f_value"):
        with pytest.raises(ValidationError):
            FeatureSelectionSpec(
                fs_method=method,
                estimator_name="lgbm",
                n_features_to_select=3,
                direction=None,
                hpo_mode="on",
            )


def test_sfs_rejects_per_iteration_hpo():
    with pytest.raises(ValidationError):
        FeatureSelectionSpec(
            fs_method="SFS",
            estimator_name="lgbm",
            n_features_to_select=3,
            direction="backward",
            hpo_mode="per_iteration",
        )


def test_hydra_only_policy_is_not_enforced_here():
    """
    The benchmark study runs CSFS with hpo_mode='off' by design, so the Hydra
    pipeline's rule that CSFS needs per_iteration/per_feature_set HPO stays in
    validate_experiment_args. Enforcing it here would break every benchmark run.
    """
    assert csfs(hpo_mode="off").hpo_mode == "off"


def test_clustering_delegates_to_validate_clustering_config():
    with pytest.raises(ValueError):
        ClusteringSpec(clustering_method="hierarchical")  # needs distance + linkage
    with pytest.raises(ValueError):
        ClusteringSpec(clustering_method="singletons", group_size=3)  # takes neither


def test_non_inferiority_ranges():
    with pytest.raises(ValidationError):
        NonInferioritySpec(margin=-0.1)
    with pytest.raises(ValidationError):
        NonInferioritySpec(alpha=0.0)
    with pytest.raises(ValidationError):
        NonInferioritySpec(n_val_folds=0)
    assert NonInferioritySpec(n_val_folds="auto").n_val_folds == "auto"


# --------------------------------------------------------------------------
# CLI round trip
# --------------------------------------------------------------------------


def parse(argv: list[str]):
    import run_fs_benchmark

    old = sys.argv
    sys.argv = ["run_fs_benchmark.py", "--benchmark", "friedman1", *argv]
    try:
        return run_fs_benchmark.parse_args()
    finally:
        sys.argv = old


# The three locked configs, mirroring exp_configs/fs_grid_q2.yaml.
LOCKED = {
    "csfs_quality": [
        "--fs-method", "CSFS", "--n-features", "4",
        "--clustering-method", "hierarchical", "--clustering-distance", "pearson",
        "--clustering-linkage", "average", "--clustering-group-size", "3",
        "--ni-test", "bootstrap_quantile",
    ],
    "csfs_balanced": [
        "--fs-method", "CSFS", "--n-features", "4",
        "--clustering-method", "hierarchical", "--clustering-distance", "pearson",
        "--clustering-linkage", "average", "--clustering-group-size", "3",
        "--ni-test", "bootstrap_quantile", "--ni-margin", "0.02",
        "--ni-margin-mode", "relative", "--ni-anchor", "best",
    ],
    "csfs_fast": [
        "--fs-method", "CSFS", "--n-features", "4",
        "--clustering-method", "hierarchical", "--clustering-distance", "pearson",
        "--clustering-linkage", "average", "--clustering-group-size", "3",
        "--ni-test", "bootstrap_quantile", "--ni-margin", "0.05",
        "--ni-margin-mode", "relative", "--collapse-redundant",
    ],
    "sfs_backward": ["--fs-method", "SFS", "--n-features", "4"],
    "mrmr": ["--fs-method", "mrmr", "--n-features", "4", "--mrmr-relevance", "mi"],
    "filter_fvalue": ["--fs-method", "f_value", "--n-features", "4"],
}


@pytest.mark.parametrize("name", sorted(LOCKED))
def test_cli_round_trip(name):
    spec = FeatureSelectionSpec.from_cli(parse(LOCKED[name]))
    assert FeatureSelectionSpec.from_cli(parse(spec.to_cli_flags())) == spec


def test_from_cli_normalises_direction_for_non_sequential_methods():
    """argparse supplies 'backward' unconditionally; the baselines ignore it."""
    assert FeatureSelectionSpec.from_cli(parse(LOCKED["mrmr"])).direction is None
    assert (
        FeatureSelectionSpec.from_cli(parse(LOCKED["sfs_backward"])).direction
        == "backward"
    )


def test_from_cli_reads_the_locked_csfs_balanced_gate():
    spec = FeatureSelectionSpec.from_cli(parse(LOCKED["csfs_balanced"]))
    assert spec.non_inferiority.margin == 0.02
    assert spec.non_inferiority.margin_mode == "relative"
    assert spec.non_inferiority.anchor == "best"
    assert spec.clustering.clustering_method == "hierarchical"


def test_to_cli_flags_refuses_fields_with_no_flag():
    """A field with no flag refuses to serialise rather than being dropped."""
    spec = csfs(non_inferiority=NonInferioritySpec(seasonal_period="180D"))
    with pytest.raises(ValueError, match="no command-line flag"):
        spec.to_cli_flags()


def test_n_val_folds_reaches_the_benchmark_cli():
    """
    The environment-robust gate is expressible in the benchmark study.

    Before --ni-n-val-folds existed, get_feature_selector's
    non_inferiority_config.get("n_val_folds", 1) pinned every benchmark run to
    K=1 while only the Hydra pipeline could ask for K > 1.
    """
    spec = csfs(non_inferiority=NonInferioritySpec(n_val_folds=3))
    assert "--ni-n-val-folds" in spec.to_cli_flags()
    assert FeatureSelectionSpec.from_cli(parse(spec.to_cli_flags())) == spec


def test_n_val_folds_defaults_to_one_on_the_cli():
    spec = FeatureSelectionSpec.from_cli(parse(LOCKED["csfs_quality"]))
    assert spec.non_inferiority.n_val_folds == 1
    assert "--ni-n-val-folds" not in spec.to_cli_flags()


def test_to_cli_flags_emits_only_non_defaults():
    flags = csfs().to_cli_flags()
    assert "--val-ratio" not in flags
    assert "--seed" not in flags
    assert "--ni-margin" not in flags


def test_gap_survives_the_round_trip():
    spec = csfs(gap=timedelta(hours=6))
    assert FeatureSelectionSpec.from_cli(parse(spec.to_cli_flags())).gap == pd.Timedelta(
        hours=6
    )


# --------------------------------------------------------------------------
# Run context
# --------------------------------------------------------------------------


def test_run_context_is_frozen_and_holds_runtime_objects():
    ctx = FSRunContext(
        datetimes=pd.Series(pd.date_range("2020-01-01", periods=3, freq="h")),
        metrics={"neg_rmse": ("rmse", "-")},
        task="regression",
    )
    assert ctx.task == "regression"
    assert ctx.automl_settings is None
    with pytest.raises(Exception):
        ctx.task = "classification"
