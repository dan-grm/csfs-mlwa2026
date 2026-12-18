"""
Declarative configuration for one feature-selection run.

Two objects, split by a single question: can a person write this down?

``FeatureSelectionSpec`` holds everything expressible in a YAML file or as a
command-line flag. It is validated, frozen, and round-trips through the
benchmark CLI. ``FSRunContext`` holds the objects that only exist once a
dataset has been loaded -- timestamps, metric callables, AutoML settings --
which no config file can carry.

Both pipelines (Hydra experiments and the FS benchmark study) build a spec and
hand it to ``build_selector``. Before this existed each assembled its own
untyped dict, and the two silently diverged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import pandas as pd
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, model_validator

from config.constants import (
    ClusteringDistance,
    ClusteringMethod,
    Direction,
    FSMethod,
    HPOMode,
    LinkageMethod,
    ModelName,
)
from feature_selection.clustering import validate_clustering_config
from feature_selection.stat_tests import (
    AlphaAdjustment,
    MarginMode,
    NIAnchor,
    NonInferiorityMethod,
)

# Methods that search over feature subsets and therefore take a direction.
_SEQUENTIAL_METHODS = ("SFS", "CSFS")
# Methods that read ``BaselineSpec``.
_BASELINE_METHODS = ("mrmr", "boruta", "powershap", "stability")

_STRICT = ConfigDict(frozen=True, extra="forbid")


class ClusteringSpec(BaseModel):
    """
    How CSFS groups candidate features each iteration.

    Field validity is method-dependent and is enforced by
    ``clustering.validate_clustering_config``, which stays the single owner of
    that rule: each clustering method must receive exactly the parameters it
    needs, and the others must be null.
    """

    model_config = _STRICT

    clustering_method: ClusteringMethod
    group_size: int | None = None
    distance: ClusteringDistance | None = None
    linkage_method: LinkageMethod | None = None
    edge_threshold: float | None = None
    resolution: float | None = None
    distance_sample_size: int | None = None

    @model_validator(mode="after")
    def _delegate_to_clustering(self) -> "ClusteringSpec":
        validate_clustering_config(**self.model_dump())
        return self


class NonInferioritySpec(BaseModel):
    """
    The gate that decides whether a smaller feature set is statistically "not
    worse" than the baseline.

    ``n_val_folds`` may be the literal ``"auto"``, which is resolved against the
    training history's span at run time; it is declarative here precisely
    because the resolution needs data the spec does not have.
    """

    model_config = _STRICT

    test: NonInferiorityMethod = "bootstrap_quantile"
    margin: float = 0.0
    margin_mode: MarginMode = "absolute"
    anchor: NIAnchor = "moving"
    alpha: float = 0.05
    alpha_adjustment: AlphaAdjustment = "none"
    n_val_folds: int | Literal["auto"] = 1
    seasonal_period: str = "365D"

    @model_validator(mode="after")
    def _check_ranges(self) -> "NonInferioritySpec":
        if self.margin < 0:
            raise ValueError(f"non_inferiority.margin must be >= 0, got {self.margin}.")
        if not 0 < self.alpha < 1:
            raise ValueError(
                f"non_inferiority.alpha must be in (0, 1), got {self.alpha}."
            )
        if self.n_val_folds != "auto" and self.n_val_folds < 1:
            raise ValueError(
                f"non_inferiority.n_val_folds must be >= 1 or 'auto', got "
                f"{self.n_val_folds}."
            )
        return self


class BaselineSpec(BaseModel):
    """
    Method-specific options for the literature baselines.

    ``alpha`` is deliberately optional rather than defaulted: boruta and
    powershap share the name but not the value (0.05 and 0.01 respectively in
    ``baselines.py``), so a single default would silently change one of them.
    ``alpha_for`` resolves it per method.
    """

    model_config = _STRICT

    relevance: Literal["f", "mi"] = "mi"  # mrmr
    max_iter: int = 100  # boruta
    max_depth: int = 7  # boruta
    alpha: float | None = None  # boruta (0.05) / powershap (0.01)
    power_iterations: int = 10  # powershap
    val_fraction: float = 0.2  # powershap
    base_method: Literal["lasso", "rf"] = "lasso"  # stability
    n_subsamples: int = 50  # stability
    sample_fraction: float = 0.5  # stability

    def alpha_for(self, fs_method: str) -> float:
        """Significance level for ``fs_method``, honouring the per-method default."""
        if self.alpha is not None:
            return self.alpha
        return 0.05 if fs_method == "boruta" else 0.01


class FeatureSelectionSpec(BaseModel):
    """
    Everything about a feature-selection run that a person can write down.

    Defaults are the values each field effectively has today when a caller
    omits it, so constructing a spec and passing it to ``build_selector``
    reproduces the behaviour of the dict it replaces.
    """

    model_config = _STRICT

    # --- required: no pipeline has a meaningful default for these
    fs_method: FSMethod
    estimator_name: ModelName
    # Values in (0, 1) are a fraction of the available features, resolved
    # against the loaded data; >= 1 is an absolute count.
    n_features_to_select: int | float

    # --- search
    direction: Direction | None = "backward"
    fixed_features: tuple[str, ...] = ()
    fast_mode: bool = True
    early_stopping: bool = False
    collapse_redundant_clusters: bool = False
    resume_at_iteration: int | None = None

    # --- scoring and validation
    scoring: str = "neg_rmse"
    aggregation_mode: str = "median"
    val_ratio: float = 0.333333
    gap: timedelta = timedelta(days=1)
    bootstrap_sample_size: int = 100

    # --- execution
    hpo_mode: HPOMode = "off"
    warm_starts: bool = False
    n_jobs: int = 1
    verbose: int = 1
    random_seed: int = 42

    # --- nested
    clustering: ClusteringSpec | None = None
    non_inferiority: NonInferioritySpec = NonInferioritySpec()
    baseline: BaselineSpec = BaselineSpec()

    @model_validator(mode="after")
    def _check_method_compatibility(self) -> "FeatureSelectionSpec":
        """
        Rules that hold in *both* pipelines.

        Deliberately excluded, because the benchmark study violates them by
        design and moving them here would break every benchmark run:
          - CSFS requiring hpo_mode in {per_iteration, per_feature_set}
          - RF_FI requiring hpo_mode == "on"
        Those stay in ``run_single_experiment.validate_experiment_args`` as
        Hydra-pipeline policy rather than facts about the method.
        """
        if self.n_features_to_select <= 0:
            raise ValueError(
                f"n_features_to_select must be positive, got "
                f"{self.n_features_to_select}."
            )

        if self.fs_method in _SEQUENTIAL_METHODS:
            if self.direction is None:
                raise ValueError(
                    f"direction is required for {self.fs_method}; must be "
                    f"'forward' or 'backward'."
                )
        elif self.direction is not None:
            raise ValueError(
                f"direction should only be specified for "
                f"{list(_SEQUENTIAL_METHODS)}, but fs_method is "
                f"'{self.fs_method}' with direction '{self.direction}'."
            )

        if self.fs_method != "CSFS":
            if self.early_stopping or self.collapse_redundant_clusters:
                raise ValueError(
                    "early_stopping and collapse_redundant_clusters are only "
                    f"supported for CSFS, not '{self.fs_method}'."
                )
            if self.clustering is not None:
                raise ValueError(
                    "clustering should only be specified for CSFS, not "
                    f"'{self.fs_method}'."
                )
        elif self.clustering is None:
            raise ValueError("CSFS requires a clustering configuration.")

        if self.fs_method in ("mutual_info", "f_value") and self.hpo_mode != "off":
            raise ValueError(
                f"{self.fs_method} is not supported with HPO enabled "
                f"(hpo_mode='{self.hpo_mode}')."
            )
        if self.fs_method == "SFS" and self.hpo_mode in (
            "per_iteration",
            "per_feature_set",
        ):
            raise ValueError(
                f"SFS is not supported with hpo_mode='{self.hpo_mode}'."
            )
        return self


    # ------------------------------------------------------------------
    # Constructors and serialisation
    # ------------------------------------------------------------------

    @classmethod
    def from_hydra(
        cls,
        cfg: Any,
        model_name: str,
        non_inferiority_config: Any = None,
    ) -> "FeatureSelectionSpec":
        """
        Build a spec from the Hydra experiment config.

        ``non_inferiority_config`` overrides ``cfg.feature_selection.non_inferiority``
        so the caller can pass a block whose ``n_val_folds: "auto"`` has already
        been resolved against the training history.
        """
        fs = cfg.feature_selection
        clustering = None
        if fs.method == "CSFS":
            c = fs.clustering
            clustering = ClusteringSpec(
                clustering_method=c.method,
                group_size=c.group_size,
                distance=c.get("distance", None),
                linkage_method=c.get("linkage", None),
                edge_threshold=c.get("edge_threshold", None),
                resolution=c.get("resolution", None),
                distance_sample_size=c.get("distance_sample_size", None),
            )
        ni = (
            non_inferiority_config
            if non_inferiority_config is not None
            else fs.get("non_inferiority", None)
        )
        baseline = fs.get("baseline", None)
        return cls(
            fs_method=fs.method,
            estimator_name=model_name,
            n_features_to_select=fs.n_features,
            direction=fs.direction,
            fast_mode=fs.fast_mode,
            early_stopping=fs.get("early_stopping", False),
            collapse_redundant_clusters=fs.get("collapse_redundant", False),
            resume_at_iteration=fs.resume_at_iteration,
            val_ratio=fs.val_ratio,
            gap=pd.to_timedelta(cfg.gap),
            bootstrap_sample_size=cfg.evaluation.n_bootstrap_samples,
            hpo_mode=cfg.hpo.mode,
            warm_starts=cfg.warm_start.enabled,
            n_jobs=cfg.n_jobs,
            verbose=3,
            random_seed=cfg.random_seed,
            clustering=clustering,
            non_inferiority=NonInferioritySpec(**_as_dict(ni)),
            baseline=BaselineSpec(**_as_dict(baseline)),
        )

    @classmethod
    def from_cli(
        cls, args: Any, *, scoring: str | None = None
    ) -> "FeatureSelectionSpec":
        """
        Build a spec from ``run_fs_benchmark``'s parsed arguments.

        ``direction`` is normalised to ``None`` for methods that do not search
        over subsets: argparse supplies 'backward' unconditionally, but the
        baselines and filters ignore it.
        """
        clustering = None
        if args.clustering_method is not None:
            clustering = ClusteringSpec(
                clustering_method=args.clustering_method,
                group_size=args.clustering_group_size,
                distance=args.clustering_distance,
                linkage_method=args.clustering_linkage,
                edge_threshold=args.clustering_edge_threshold,
                resolution=args.clustering_resolution,
                distance_sample_size=args.distance_sample_size,
            )
        n_features = args.n_features
        if n_features is not None and n_features >= 1:
            n_features = int(round(n_features))
        return cls(
            fs_method=args.fs_method,
            estimator_name=args.model,
            n_features_to_select=n_features,
            direction=(
                args.direction if args.fs_method in _SEQUENTIAL_METHODS else None
            ),
            early_stopping=args.early_stopping,
            collapse_redundant_clusters=args.collapse_redundant,
            val_ratio=args.val_ratio,
            gap=pd.to_timedelta(args.gap),
            bootstrap_sample_size=args.n_bootstrap,
            random_seed=args.seed,
            scoring=scoring or args.scoring or "neg_rmse",
            verbose=3 if args.verbose else 1,
            clustering=clustering,
            non_inferiority=NonInferioritySpec(
                test=args.ni_test,
                margin=args.ni_margin,
                margin_mode=args.ni_margin_mode,
                anchor=args.ni_anchor,
                alpha=args.ni_alpha,
                alpha_adjustment=args.ni_alpha_adjustment,
                n_val_folds=args.ni_n_val_folds,
            ),
            baseline=BaselineSpec(
                relevance=args.mrmr_relevance,
                base_method=args.stability_base,
                power_iterations=args.powershap_iterations,
            ),
        )


    @classmethod
    def from_flag_dict(
        cls,
        flags: dict[str, Any],
        *,
        fs_method: str,
        estimator_name: str,
        n_features_to_select: int | float,
        scoring: str | None = None,
    ) -> "FeatureSelectionSpec":
        """
        Build a spec from a grid spec's ``{cli-key: value}`` args block.

        The inverse of :meth:`to_cli_flags` for the mapping form used in
        ``exp_configs/fs_grid_*.yaml``, so the grid driver never has to
        hand-assemble argv. Unknown keys raise rather than being emitted blindly.
        """
        sections: dict[str, dict[str, Any]] = {
            "spec": {},
            "clustering": {},
            "non_inferiority": {},
            "baseline": {},
        }
        for key, value in flags.items():
            target = _FLAG_TO_FIELD.get(f"--{key}")
            if target is None:
                raise ValueError(
                    f"Unknown feature-selection option '{key}' in the grid spec."
                )
            section, field = target
            sections[section][field] = value

        clustering = (
            ClusteringSpec(**sections["clustering"]) if sections["clustering"] else None
        )
        fields = dict(sections["spec"])
        if scoring is not None:
            fields["scoring"] = scoring
        if fs_method not in _SEQUENTIAL_METHODS:
            fields.pop("direction", None)
            fields["direction"] = None
        return cls(
            fs_method=fs_method,
            estimator_name=estimator_name,
            n_features_to_select=n_features_to_select,
            clustering=clustering,
            non_inferiority=NonInferioritySpec(**sections["non_inferiority"]),
            baseline=BaselineSpec(**sections["baseline"]),
            **fields,
        )

    def to_cli_flags(self) -> list[str]:
        """
        Serialise to ``run_fs_benchmark`` flags, emitting only non-defaults.

        Raises ``ValueError`` if a field that differs from its default has no
        flag to carry it -- silently dropping such a field is how two pipelines
        drift apart. ``seasonal_period`` is one such field: it only means
        something on the Hydra path, where ``n_val_folds: "auto"`` is resolved.
        """
        flags: list[str] = []
        for model, mapping in (
            (self, _SPEC_FLAGS),
            (self.clustering, _CLUSTERING_FLAGS),
            (self.non_inferiority, _NI_FLAGS),
            (self.baseline, _BASELINE_FLAGS),
        ):
            if model is None:
                continue
            for name, field in type(model).model_fields.items():
                if name in _NESTED_FIELDS:
                    continue  # handled by their own mapping in this same loop
                value = getattr(model, name)
                if value == field.default or value is None:
                    continue
                flag = mapping.get(name)
                if flag is None:
                    raise ValueError(
                        f"{type(model).__name__}.{name}={value!r} differs from its "
                        f"default but has no command-line flag; it cannot be "
                        f"expressed as a benchmark run."
                    )
                if name in _STORE_TRUE_FIELDS:
                    flags.append(flag)
                elif name == "verbose":
                    if value != 3:
                        raise ValueError(
                            f"verbose={value!r} cannot be expressed on the "
                            f"command line (only 1 or 3)."
                        )
                    flags.append(flag)
                else:
                    flags.extend([flag, _flag_value(value)])
        return flags


def _as_dict(block: Any) -> dict:
    """Normalise an OmegaConf node, mapping or None to a plain dict."""
    if block is None:
        return {}
    if isinstance(block, dict):
        return dict(block)
    return OmegaConf.to_container(block, resolve=True)


def _flag_value(value: Any) -> str:
    if isinstance(value, timedelta):
        return pd.Timedelta(value).isoformat()
    return str(value)


_SPEC_FLAGS = {
    "fs_method": "--fs-method",
    "estimator_name": "--model",
    "n_features_to_select": "--n-features",
    "direction": "--direction",
    "val_ratio": "--val-ratio",
    "gap": "--gap",
    "bootstrap_sample_size": "--n-bootstrap",
    "random_seed": "--seed",
    "scoring": "--scoring",
    "early_stopping": "--early-stopping",
    "collapse_redundant_clusters": "--collapse-redundant",
    "verbose": "--verbose",
}
_CLUSTERING_FLAGS = {
    "clustering_method": "--clustering-method",
    "group_size": "--clustering-group-size",
    "distance": "--clustering-distance",
    "linkage_method": "--clustering-linkage",
    "edge_threshold": "--clustering-edge-threshold",
    "resolution": "--clustering-resolution",
    "distance_sample_size": "--distance-sample-size",
}
_NI_FLAGS = {
    "test": "--ni-test",
    "margin": "--ni-margin",
    "margin_mode": "--ni-margin-mode",
    "anchor": "--ni-anchor",
    "alpha": "--ni-alpha",
    "alpha_adjustment": "--ni-alpha-adjustment",
    "n_val_folds": "--ni-n-val-folds",
}
_BASELINE_FLAGS = {
    "relevance": "--mrmr-relevance",
    "base_method": "--stability-base",
    "power_iterations": "--powershap-iterations",
}
_STORE_TRUE_FIELDS = {"early_stopping", "collapse_redundant_clusters"}
_NESTED_FIELDS = {"clustering", "non_inferiority", "baseline"}
# Inverse of the flag maps above, for from_flag_dict.
_FLAG_TO_FIELD = {
    **{flag: ("spec", field) for field, flag in _SPEC_FLAGS.items()},
    **{flag: ("clustering", field) for field, flag in _CLUSTERING_FLAGS.items()},
    **{flag: ("non_inferiority", field) for field, flag in _NI_FLAGS.items()},
    **{flag: ("baseline", field) for field, flag in _BASELINE_FLAGS.items()},
}


@dataclass(frozen=True)
class FSRunContext:
    """
    The half of a run's configuration that cannot be written down.

    Deliberately a stdlib dataclass rather than a pydantic model: these are
    runtime objects pydantic cannot meaningfully validate, and the difference
    in construct marks the seam.
    """

    datetimes: pd.Series
    metrics: dict[str, tuple[str, str]]
    task: Literal["regression", "classification"]
    automl_settings: dict | None = None
    automl_ws_settings: dict | None = None
    automl_log_dir: Any = None
