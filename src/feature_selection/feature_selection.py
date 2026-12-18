import time
from pathlib import Path
from typing import Optional, Literal, Any, Union
import logging
import shutil

from lightning import seed_everything
from sklearn.base import (
    BaseEstimator,
    TransformerMixin,
    RegressorMixin,
    ClassifierMixin,
    clone,
)
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
    SequentialFeatureSelector as OriginalSequentialFeatureSelector,
)
from sklearn.dummy import DummyRegressor
import numpy as np
import pandas as pd
import random
from flaml import AutoML

from feature_selection.baselines import (
    BorutaSelector,
    MRMRSelector,
    PowerSHAPSelector,
    StabilitySelector,
)
from feature_selection.clustering import (
    create_feature_clusters,
    get_feature_importance,
)
from feature_selection.stat_tests import (
    ALPHA_ADJUSTMENTS,
    MARGIN_MODES,
    NI_ANCHORS,
    NON_INFERIORITY_METHODS,
    NonInferiorityResult,
    non_inferiority_test,
)
from models.models import get_automl_with_registered_models, get_sklearn_estim
from training.logging import FSLogger
from utils.eval import evaluate_on_test_set, aggregate
from data.data_processing import DataUtils

from utils.misc import unflatten_dict, flatten_dict
from feature_selection.spec import (
    _BASELINE_METHODS,
    _SEQUENTIAL_METHODS,
    BaselineSpec,
    ClusteringSpec,
    FeatureSelectionSpec,
    FSRunContext,
    NonInferioritySpec,
)


def build_selector(
    spec: FeatureSelectionSpec,
    context: FSRunContext,
    logger: Optional[FSLogger] = None,
) -> BaseEstimator | TransformerMixin | RegressorMixin | ClassifierMixin:
    """
    Instantiate a scikit-learn compatible feature selector.

    :param spec: Validated declarative configuration of the run.
    :param context: Runtime objects derived from the loaded data.
    :param logger: Artifact logger. Only CSFS and SFS use one; the baselines
        and the filter methods ignore it.
    """
    if spec.fs_method == "CSFS":
        ni = spec.non_inferiority
        if ni.n_val_folds == "auto":
            raise ValueError(
                "non_inferiority.n_val_folds='auto' must be resolved against the "
                "training history before building a selector."
            )
        return ClusterSequentialFeatureSelector(
            estimator_name=spec.estimator_name,
            fixed_features=list(spec.fixed_features),
            direction=spec.direction,
            metrics=context.metrics,
            aggregation_mode=spec.aggregation_mode,
            task=context.task,
            val_ratio=spec.val_ratio,
            gap=pd.Timedelta(spec.gap),
            datetimes=context.datetimes,
            bootstrap_sample_size=spec.bootstrap_sample_size,
            n_features_to_select=spec.n_features_to_select,
            verbose=spec.verbose,
            hpo_mode=spec.hpo_mode,
            automl_settings=context.automl_settings,
            automl_ws_settings=context.automl_ws_settings,
            automl_log_dir=context.automl_log_dir,
            logger=logger,
            warm_starts=spec.warm_starts,
            random_seed=spec.random_seed,
            scoring=spec.scoring,
            fast_mode=spec.fast_mode,
            early_stopping=spec.early_stopping,
            collapse_redundant_clusters=spec.collapse_redundant_clusters,
            clustering_config=spec.clustering.model_dump(),
            resume_at_iteration=spec.resume_at_iteration,
            tolerance_margin=ni.margin,
            beta=ni.alpha,
            ni_test_method=ni.test,
            margin_mode=ni.margin_mode,
            ni_anchor=ni.anchor,
            alpha_adjustment=ni.alpha_adjustment,
            n_val_folds=ni.n_val_folds,
        )

    if spec.fs_method == "SFS":
        return SequentialFeatureSelector(
            estimator_name=spec.estimator_name,
            n_features_to_select=spec.n_features_to_select,
            datetimes=context.datetimes,
            gap=pd.Timedelta(spec.gap),
            task=context.task,
            direction=spec.direction,
            automl_settings=(
                context.automl_settings if spec.hpo_mode == "on" else None
            ),
            tol=None,
            scoring=spec.scoring,
            val_ratio=spec.val_ratio,
            n_jobs=spec.n_jobs,
        )

    if spec.fs_method in _BASELINE_METHODS:
        baseline = spec.baseline
        if spec.fs_method == "mrmr":
            return MRMRSelector(
                n_features_to_select=spec.n_features_to_select,
                relevance=baseline.relevance,
                random_seed=spec.random_seed,
            )
        if spec.fs_method == "boruta":
            return BorutaSelector(
                n_features_to_select=spec.n_features_to_select,
                max_iter=baseline.max_iter,
                alpha=baseline.alpha_for("boruta"),
                max_depth=baseline.max_depth,
                random_seed=spec.random_seed,
                n_jobs=spec.n_jobs,
            )
        if spec.fs_method == "powershap":
            estimator_name = spec.estimator_name
            if estimator_name not in ["lgbm", "xgboost", "rf"]:
                logging.info(
                    f"[build_selector] PowerSHAP requires a tree-based model for "
                    f"SHAP computation; using 'lgbm' instead of '{estimator_name}'."
                )
                estimator_name = "lgbm"
            return PowerSHAPSelector(
                estimator_name=estimator_name,
                power_iterations=baseline.power_iterations,
                alpha=baseline.alpha_for("powershap"),
                val_fraction=baseline.val_fraction,
                n_features_to_select=spec.n_features_to_select,
                random_seed=spec.random_seed,
                n_jobs=spec.n_jobs,
            )
        return StabilitySelector(
            n_features_to_select=spec.n_features_to_select,
            base_method=baseline.base_method,
            n_subsamples=baseline.n_subsamples,
            sample_fraction=baseline.sample_fraction,
            random_seed=spec.random_seed,
            n_jobs=spec.n_jobs,
        )

    if spec.fs_method in ["f_value", "mutual_info", "RF_FI"]:
        if spec.fs_method in ["f_value", "mutual_info"]:
            if context.task == "classification":
                score_func = (
                    f_classif if spec.fs_method == "f_value" else mutual_info_classif
                )
            else:
                score_func = (
                    f_regression
                    if spec.fs_method == "f_value"
                    else mutual_info_regression
                )
        else:
            assert spec.hpo_mode == "on", (
                "RF_FI feature importance method only supported with hpo turned on, because it is intended that hyperparameters are tuned for better feature importance estimation"
            )
            score_func = lambda X, y: get_feature_importance(
                X, y, automl_settings=context.automl_settings
            )
        return SelectKBest(score_func=score_func, k=spec.n_features_to_select)

    raise NotImplementedError(f"fs_method {spec.fs_method} not implemented")


# Keys of the legacy fs_config dict that belong to FSRunContext rather than the spec.
_CONTEXT_KEYS = {
    "datetimes",
    "metrics",
    "task",
    "automl_settings",
    "automl_ws_settings",
    "automl_log_dir",
}
# Legacy keys that were written but never read.
_IGNORED_KEYS = {"n_features", "feature_level_hpo_mode"}


def get_feature_selector(
    logger: Optional[FSLogger], config: dict
) -> BaseEstimator | TransformerMixin | RegressorMixin | ClassifierMixin:
    """
    Adapter from the legacy ``fs_config`` dict to :func:`build_selector`.

    Superseded by ``FeatureSelectionSpec`` + ``build_selector``; kept so that
    callers still passing a dict keep working. Slated for removal once every
    call site is migrated.

    :param logger: A logger instance for collecting logs, metrics and artifacts.
    :param config: Configuration dictionary. Must include 'fs_method'.
    """
    fs_method = config["fs_method"]
    fields: dict[str, Any] = {
        key: value
        for key, value in config.items()
        if key not in _CONTEXT_KEYS
        and key not in _IGNORED_KEYS
        and key
        not in {"clustering_config", "non_inferiority_config", "baseline_config"}
    }
    # The legacy dict carried a direction for every method; only the sequential
    # ones ever read it.
    if fs_method not in _SEQUENTIAL_METHODS:
        fields["direction"] = None
    # ...and a clustering block whose values are all None outside CSFS.
    if fs_method == "CSFS":
        fields["clustering"] = ClusteringSpec(**config["clustering_config"])
    fields["non_inferiority"] = NonInferioritySpec(
        **(config.get("non_inferiority_config") or {})
    )
    fields["baseline"] = BaselineSpec(**(config.get("baseline_config") or {}))

    spec = FeatureSelectionSpec(**fields)
    context = FSRunContext(
        datetimes=config.get("datetimes"),
        metrics=config.get("metrics"),
        task=config.get("task"),
        automl_settings=config.get("automl_settings"),
        automl_ws_settings=config.get("automl_ws_settings"),
        automl_log_dir=config.get("automl_log_dir"),
    )
    return build_selector(spec, context, logger=logger)


def dict_k_fold_lists_to_dict(d: dict, k: int) -> dict:
    flat_d = flatten_dict(d)
    for _key in flat_d.keys():
        if isinstance(flat_d[_key], list) and len(flat_d[_key]) == k:
            flat_d[_key] = dict(enumerate(flat_d[_key]))
    return unflatten_dict(flat_d)


class ClusterSequentialFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Cluster-based Sequential Feature Selector (CSFS) implementation.
    """

    def __init__(
        self,
        estimator_name: str,
        fixed_features: list,
        metrics: dict,
        scoring: str,
        val_ratio: float,
        gap: pd.Timedelta,
        datetimes: pd.Series,
        clustering_config: dict,
        logger: FSLogger,
        task: Literal["classification", "regression"],
        direction: str = "backward",
        cv: Optional[list[tuple] | Any] = None,
        bootstrap_sample_size: Optional[int] = None,
        n_features_to_select: int = 1,
        verbose=1,
        aggregation_mode: Literal["median", "mean", "min", "max"] = "median",
        hpo_mode: Literal["off", "per_feature_set", "per_iteration"] = "off",
        automl_settings: dict = None,
        automl_ws_settings: dict = None,
        warm_starts: bool = True,
        fast_mode: bool = True,
        early_stopping: bool = False,
        collapse_redundant_clusters: bool = False,
        tolerance_margin: float = 0.0,
        beta: float = 0.05,
        ni_test_method: Literal[
            "bootstrap_quantile", "t_test", "wilcoxon"
        ] = "bootstrap_quantile",
        margin_mode: Literal["absolute", "relative"] = "absolute",
        ni_anchor: Literal["moving", "original", "best"] = "moving",
        alpha_adjustment: Literal["none", "bonferroni"] = "none",
        n_val_folds: int = 1,
        random_seed: Optional[int] = None,
        automl_log_dir: Optional[Path] = None,
        resume_at_iteration: Optional[int] = None,
    ):
        """
        Extension of Sequential Feature Selection based on feature clusters.

        CONFIDENCE INTERVALS - CV or Test set bootstrapping is supported for confidence intervals. Currently, you cannot use both simultaneously.
        TEST SET BOOTSTRAPPING
        - You need to define the training set by its indices `train_idx`
        - The number of iterations must be given as `bootstrap_n_iterations`
        - Instead of just one value per metric, you will receive a list of <bootstrap_n_iterations> values
        CV
        - The folds must be defined by an SKLearn CV object, or a list of (train_idx, val_idx) tuples
        - Instead of just one value per metric, you will receive a list of <n_folds> values
        LOGGING - The following things are logged
        - ordered list cluster_ids being discarded or added, depending if it's forward or backward
        - ALL scores for all iterations and feature sets
        - List with length equal to number of iterations with just the best result of each iteration that leaded to the discarding/added decision
        - Best hyperparameters
        - The logs will be stored in the File System via FSLogger

        :param estimator_name: Name of the estimator to use (registered in models.py)
        :param fixed_features: List of feature names that should always be included. Not subject to selection und not counted in n_features_to_select.
        :param direction: 'backward' or 'forward'
        :param metrics: Dictionary of metric functions to evaluate performance. Format: {'log_metric_name': ('metric_name', Lit
        :param scoring: Key of the metric to use for ranking feature sets
        :param val_ratio: Ratio of validation set size to the whole dataset size for temporal split
        :param gap: Gap between training and validation set for time series split
        :param datetimes: Pandas Series with datetime values for time series split
        :param clustering_config: Configuration dictionary for feature clustering
        :param logger: Logger instance for logging metrics and artifacts
        :param task: 'classification' or 'regression'
        :param cv: Cross-validation splitting strategy
        :param bootstrap_sample_size: Number of bootstrap samples for test set bootstrapping
        :param n_features_to_select: Desired number of features to select. Default: 1
        :param verbose: Verbosity level. Default: 1
        :param aggregation_mode: 'median', 'mean', 'min', or 'max' for aggregating CV or bootstrap results. Default: 'median'
        :param hpo_mode: 'off', 'per_feature_set', or 'per_iteration' for hyperparameter optimization. Default: 'off'
        :param automl_settings: AutoML settings for hyperparameter optimization
        :param automl_ws_settings: AutoML settings for warm-start hyperparameter optimization
        :param warm_starts: Whether to use warm-start hyperparameter optimization. Default: True
        :param fast_mode: Whether to enable fast mode (stop evaluating clusters after first non-inferior cluster). Default: True
        :param early_stopping: Whether to enable early stopping if no feature is non-inferior at feature-level testing. Default: False
        :param collapse_redundant_clusters: Whether to enable the cluster-collapse tier: if no whole-cluster
            removal is non-inferior, test removing all but a representative (the cluster medoid) of each
            multi-feature cluster in a single non-inferiority test before falling back to feature-level
            testing. Collapses a mutually redundant cluster of size k in one iteration instead of k-1.
            First-acceptance applies across tiers (consistent with fast_mode). Only supported for
            direction='backward' and not compatible with resume_at_iteration. Default: False
        :param tolerance_margin: Non-inferiority margin delta (>= 0). Interpreted according to margin_mode. Default: 0.0
        :param beta: Significance level alpha for non-inferiority testing. Default: 0.05
        :param ni_test_method: Statistical test for non-inferiority: 'bootstrap_quantile' (original CSFS criterion),
            't_test' (one-sided paired t-test), or 'wilcoxon' (one-sided signed-rank test).
            See feature_selection.stat_tests for formal definitions. Default: 'bootstrap_quantile'
        :param margin_mode: 'absolute' (margin in score units) or 'relative' (margin as fraction of
            |median(baseline score)|). Default: 'absolute'
        :param ni_anchor: Reference set each candidate removal is tested against. 'moving' (default):
            the previous iteration's set, giving only a per-step guarantee whose small losses can
            compound into unbounded drift from the original feature set. 'original': the static
            full-feature set (enforces cumulative non-inferiority; can be overly strict). 'best':
            high-water-mark anchor max(original, best accepted set so far) - bounds cumulative drift
            while banking genuine improvements. See feature_selection.stat_tests.NI_ANCHORS. Default: 'moving'
        :param alpha_adjustment: Multiplicity adjustment of the significance level across the candidate
            comparisons of one iteration: 'none' or 'bonferroni'. Default: 'none'
        :param n_val_folds: Number of temporally-disjoint validation windows for environment-robust
            non-inferiority testing. 1 (default) reproduces the single temporal split defined by
            `val_ratio`. For K > 1 the timeline is split into K+1 equal consecutive blocks; fold i
            trains on blocks 1..i and validates on block i+1 (expanding window, `gap` respected at
            each boundary), and a candidate is non-inferior only if the NI test passes in EVERY
            fold (intersection-union test -> level-alpha overall without adjustment). This guards
            against features that only validate well in some temporal environments (e.g. calendar
            features memorizing year-over-year seasonality). Requires bootstrap_sample_size and is
            mutually exclusive with `cv`/`val_ratio`.
        :param random_seed: Random seed for reproducibility. Default: None
        :param automl_log_dir: Directory to store AutoML logs. Default: None
        :param resume_at_iteration: Iteration number to resume from. Logs until this iteration must be present in the logger. Default: None
        """
        self.estimator_name = estimator_name
        self.fixed_features = fixed_features
        self.direction = direction
        self.metrics = metrics
        self.scoring = scoring
        self.aggregation_mode = aggregation_mode
        self.cv = cv
        self.bootstrap_sample_size = bootstrap_sample_size
        self.val_ratio = val_ratio
        self.gap = gap
        self.datetimes = datetimes
        self.n_features_to_select = n_features_to_select
        self.verbose = verbose
        self.support_ = None
        self.history_ = []
        self.hpo_mode = hpo_mode
        self.fast_stop = fast_mode
        self.early_stopping = early_stopping
        self.collapse_redundant_clusters = collapse_redundant_clusters
        self.tolerance_margin = tolerance_margin
        self.beta = beta
        self.ni_test_method = ni_test_method
        self.margin_mode = margin_mode
        self.ni_anchor = ni_anchor
        # High-water-mark / static anchor score array (shape (n_val_folds * n_bootstrap,))
        # for the 'original'/'best' anchor modes; None until the first baseline is evaluated.
        self._anchor_scores: Optional[np.ndarray] = None
        self.alpha_adjustment = alpha_adjustment
        self.n_val_folds = n_val_folds
        self.warm_starts = warm_starts
        self.automl_settings = automl_settings
        self.automl_ws_settings = automl_ws_settings
        self.automl_log_dir = automl_log_dir
        self.logger = logger
        self.task = task
        self.clustering_config = clustering_config
        self.random_seed = random_seed
        self.resume_at_iteration = resume_at_iteration
        # self.logging_prefix = logging_prefix if logging_prefix == '' or logging_prefix[
        #     -1] == '/' else logging_prefix + '/'

        if direction not in ["backward", "forward"]:
            raise ValueError("direction must be 'backward' or 'forward'")

        if collapse_redundant_clusters and direction != "backward":
            raise ValueError(
                "collapse_redundant_clusters is only supported for direction='backward'."
            )
        if collapse_redundant_clusters and resume_at_iteration is not None:
            raise ValueError(
                "collapse_redundant_clusters is not compatible with resume_at_iteration "
                "(state restoration assumes split-off clusters are singletons)."
            )

        if aggregation_mode not in ["median", "avg", "min", "max"]:
            raise ValueError("ranking must be 'median', 'avg', 'min', or 'max'")

        if ni_test_method not in NON_INFERIORITY_METHODS:
            raise ValueError(f"ni_test_method must be one of {NON_INFERIORITY_METHODS}")
        if margin_mode not in MARGIN_MODES:
            raise ValueError(f"margin_mode must be one of {MARGIN_MODES}")
        if ni_anchor not in NI_ANCHORS:
            raise ValueError(f"ni_anchor must be one of {NI_ANCHORS}")
        if alpha_adjustment not in ALPHA_ADJUSTMENTS:
            raise ValueError(f"alpha_adjustment must be one of {ALPHA_ADJUSTMENTS}")
        if tolerance_margin < 0:
            raise ValueError("tolerance_margin must be >= 0")
        if not 0 < beta < 1:
            raise ValueError("beta must be in (0, 1)")

        if self.hpo_mode != "off" and self.automl_settings is None:
            raise ValueError("automl_config must be provided if hpo is turned on.")

        if self.warm_starts:
            if self.automl_ws_settings is None:
                raise ValueError(
                    "automl_ws_settings must be provided if warm_starts is turned on."
                )

            self.automl_ws_settings = self.automl_settings.copy()
            self.automl_ws_settings.update(automl_ws_settings)

        if self.cv is not None and self.val_ratio is not None:
            raise ValueError("Either cv or val_ratio can be provided, not both.")

        if not isinstance(n_val_folds, int) or n_val_folds < 1:
            raise ValueError(f"n_val_folds must be a positive integer, got {n_val_folds!r}")
        if n_val_folds > 1:
            if self.cv is not None:
                raise ValueError("n_val_folds > 1 is mutually exclusive with an explicit cv.")
            if self.bootstrap_sample_size is None:
                raise ValueError(
                    "n_val_folds > 1 requires bootstrap_sample_size (the per-fold NI test "
                    "operates on fixed-length bootstrap score arrays)."
                )

        if self.cv is None:
            if self.n_val_folds == 1:
                train_val_indices = DataUtils.get_time_split_indices(
                    self.datetimes,
                    gap=self.gap,
                    split_ratio=(1 - self.val_ratio, self.val_ratio),
                )
                self.cv = [(train_val_indices[0], train_val_indices[1])]
            else:
                # Expanding-window folds over K+1 equal consecutive time blocks:
                # fold i trains on blocks 1..i and validates on block i+1. The NI test is
                # then applied per fold and combined as an intersection-union test
                # (see _run_non_inferiority_test).
                k = self.n_val_folds
                ratios = [1.0 / (k + 1)] * k
                ratios.append(1.0 - sum(ratios))  # exact sum of 1.0 in float arithmetic
                blocks = DataUtils.get_time_split_indices(
                    self.datetimes, gap=self.gap, split_ratio=tuple(ratios)
                )
                self.cv = [
                    (np.concatenate(blocks[: i + 1]), blocks[i + 1]) for i in range(k)
                ]

        if self.scoring not in self.metrics.keys():
            raise ValueError("scoring must be one of the provided metrics' keys.")

        seed_everything(random_seed)

        self.curr_iteration = -1
        self._selected_cluster_ids: list[int] = []
        self._cluster_priorities = {}
        self._fit_successful = False

    def fit(self, X: pd.DataFrame, y: Union[np.ndarray, pd.Series]):
        if self._fit_successful:
            raise RuntimeError("Already fitted. Re-instantiate to refit.")

        X, y = self._validate_fit_input(X, y)
        self.cv = self._prepare_cv(X, y)
        self._console_log("Creating feature clusters for CSFS.")
        _t0_create_feature_clusters = time.perf_counter()
        self.clusters = create_feature_clusters(
            X=X,
            y=y,
            task=self.task,
            automl_settings=self.automl_settings,
            random_seed=self.random_seed,
            **self.clustering_config,
        )
        _t1_create_feature_clusters = time.perf_counter()
        feature_clustering_duration = (
            _t1_create_feature_clusters - _t0_create_feature_clusters
        )

        self._console_log(
            f"Finished feature clustering in {feature_clustering_duration} s. Using the following {len(self.clusters)} clusters for CSFS:\n"
            + "\n".join(
                f"Cluster {i}: {cluster}" for i, cluster in self.clusters.items()
            )
        )

        X, y = self._validate_clusters(X, y)

        if self.bootstrap_sample_size is not None:
            logging.debug("Generating bootstrap indices for test set bootstrapping.")
            self.bootstrap_indices = {
                fold_id: np.random.randint(
                    low=0,
                    high=len(train_val_idx[1]),
                    size=(self.bootstrap_sample_size, len(train_val_idx[1])),
                )
                for fold_id, train_val_idx in enumerate(self.cv)
            }
        else:
            self.bootstrap_indices = None

        # Reset the anchor each fit; (re)populated from the iteration-0 baseline below.
        self._anchor_scores = None

        self._console_log(self.describe_cv(), method_name="fit")

        if self.resume_at_iteration is not None:
            self._restore_state()
        else:
            self.logger.save_object("initial_clusters", self.clusters)
            self.logger.log_metrics(
                {"feature_clustering_duration": feature_clustering_duration}
            )

        while not self._has_finished():
            self.curr_iteration += 1
            self._console_log(
                f"Starting iteration {self.curr_iteration + 1}", method_name="fit"
            )
            self._console_log(
                f"Current selected feature count: {self._currently_selected_features()}",
                method_name="fit",
            )
            self._console_log(
                f"Desired feature count: {self.n_features_to_select}", method_name="fit"
            )

            current_features = self._get_current_features(
                clusters_under_test=self._get_cluster_queue(),
                curr_selected_cluster_ids=self._selected_cluster_ids,
                curr_tested_cluster_id=None,
                curr_tested_feature=None,
            )

            if self.warm_starts:
                self._run_hpo_warmup(X, y, current_features, self.cv)

            if self.hpo_mode == "per_iteration":
                self._run_hpo(X, y, current_features, self.cv)

            self._create_baseline(X, y, current_features, self.cv)
            self._update_anchor()

            selected_cluster_id = None
            for j, (cluster_id, cluster) in enumerate(
                self._get_cluster_queue().items()
            ):
                self._console_log(
                    f"Evaluating cluster {j + 1}/{len(self._get_cluster_queue())}: {cluster}"
                )
                # cluster: Feature cluster to be tested in this loop.
                # cluster_id: ID of the cluster being tested.

                current_features = self._get_current_features(
                    clusters_under_test=self._get_cluster_queue(),
                    curr_selected_cluster_ids=self._selected_cluster_ids,
                    curr_tested_cluster_id=cluster_id,
                    curr_tested_feature=None,
                )
                self._console_log(f"Current features: {current_features}")

                if len(current_features) == 0:
                    if j > 0:
                        raise RuntimeError(
                            "No features would remain after removing cluster, but not the first (and only, as expected) cluster."
                        )
                    self._console_log(
                        f"Skipping evaluation of cluster {cluster_id} because no features would remain."
                    )
                    continue

                t0 = time.perf_counter()
                self._evaluate_cluster(X, y, current_features, self.cv, cluster_id)
                t1 = time.perf_counter()
                self._console_log(
                    f"Cluster {cluster_id} evaluated in {t1 - t0:.2f} seconds."
                )

                if (
                    self.fast_stop
                    and not self._would_violate_selection_size(cluster_id)
                    and self._cluster_non_inferior(cluster_id)
                ):
                    selected_cluster_id = cluster_id
                    self._console_log(
                        f"Fast mode: Cluster {cluster_id} passed non-inferiority test. Skipping evaluation of other clusters."
                    )
                    self.logger.log_metrics({"fast_stop_cluster_id": cluster_id})
                    self.logger.log_metrics(
                        {"fast_stop_iteration": self.curr_iteration}
                    )
                    self.logger.log_metrics({"fast_stop_evaluated_clusters": j + 1})
                    break

            # First cluster that is non-inferior and respects selection size is chosen
            if selected_cluster_id is None:
                for cluster_id, cluster in self._get_cluster_queue().items():
                    if self._would_violate_selection_size(cluster_id):
                        continue
                    if self._cluster_non_inferior(cluster_id):
                        self._console_log(
                            f"Cluster {cluster_id} passed non-inferiority test."
                        )
                        selected_cluster_id = cluster_id
                        break

            if selected_cluster_id is None and self.collapse_redundant_clusters:
                # Collapse tier: no whole-cluster removal was non-inferior, so test
                # keeping only a representative per multi-feature cluster (i.e.,
                # removing the complement) before falling back to feature-level testing.
                selected_cluster_id = self._run_collapse_tier(X, y)

            if selected_cluster_id is None:
                self._console_log(
                    f"No cluster was non-inferior, entering feature-level testing."
                )
                self.logger.log_metrics(
                    {"feature_level_iteration": self.curr_iteration}
                )
                # No cluster was non-inferior, enter feature-level testing
                selected_feature = None
                all_features = dict()
                evaluated_features = 0
                for cluster_id, cluster in self._get_cluster_queue().items():
                    if selected_feature is not None:
                        break
                    if len(cluster) == 1:
                        # skip single-feature clusters because they were already tested at cluster level above
                        continue
                    for feature in cluster:
                        all_features[feature] = cluster_id
                        current_features = self._get_current_features(
                            clusters_under_test=self._get_cluster_queue(),
                            curr_selected_cluster_ids=self._selected_cluster_ids,
                            curr_tested_feature=feature,
                            curr_tested_cluster_id=None,
                        )
                        self._evaluate_feature(
                            X, y, current_features, self.cv, feature_name=feature
                        )
                        evaluated_features += 1
                        if self._feature_non_inferior(feature):
                            # First feature that is non-inferior is selected
                            self._console_log(
                                f"Feature '{feature}' passed non-inferiority test."
                            )
                            selected_feature = feature
                            break
                self.logger.log_metrics(
                    {"feature_level_evaluated_features": evaluated_features}
                )
                if selected_feature is None and self.early_stopping:
                    # No feature was non-inferior, stop if early stopping is enabled
                    self._console_log("CSFS procedure stopped due to early stopping.")
                    break
                elif selected_feature is not None:
                    selected_feature_or_cluster = selected_feature
                else:
                    # Otherwise, select the best feature or cluster
                    self._console_log(
                        "No feature was non-inferior, selecting best feature or cluster."
                    )
                    self.logger.log_metrics(
                        {
                            "feature_level_none_non-inferior_iteration": self.curr_iteration
                        }
                    )
                    selected_feature_or_cluster = self._get_best_cluster(
                        list(all_features.keys())
                        + list(self._get_cluster_queue().keys())
                    )

                # selected_feature_or_cluster is either a cluster_id (int) or a feature_name (str)
                if selected_feature_or_cluster in self._get_cluster_queue().keys():
                    # It's a cluster_id and thus can be directly selected
                    selected_cluster_id = selected_feature_or_cluster
                else:
                    # It's a feature name, create a new cluster with just this feature
                    selected_cluster_id = self._add_cluster(
                        origin_cluster_id=all_features[selected_feature_or_cluster],
                        feature_name=selected_feature_or_cluster,
                    )

                    self._console_log(
                        f"Added new cluster (id={selected_cluster_id}): [{selected_feature_or_cluster}]."
                    )

            if selected_cluster_id is None:
                raise RuntimeError(
                    "No cluster selected for removal/addition, but procedure not stopped."
                )
            self._selected_cluster_ids.append(selected_cluster_id)

            self._console_log(f"Added/removed cluster with id={selected_cluster_id}")
            self.logger.log_metrics(
                {"selected_cluster_id": selected_cluster_id}, step=self.curr_iteration
            )

        self._console_log(f"CSFS procedure done!", method_name="fit")
        self.logger.save_object("final_clusters", self.clusters)

        self._fit_successful = True

        return self

    def _restore_state(self) -> None:
        """
        Restores the state of the feature selector from logs in the logger.
        Starts from self.resume_at_iteration, if provided.
        :return: None
        """
        if self.resume_at_iteration is None:
            return
        # Step 1: Delete all "future" logs
        directories_to_delete = [self.logger.log_dir / "testing"]
        for typ in ["training", "validation", "warmup", "automl"]:
            directories_to_delete.extend(
                [
                    (self.logger.log_dir / d)
                    for d in (self.logger.log_dir / typ).iterdir()
                    if (self.logger.log_dir / d).is_dir()
                    and int(d.name) >= self.resume_at_iteration
                ]
            )

        # Step 2: Validate clustering
        original_clusters = self.logger.fetch_object("initial_clusters")
        if original_clusters != self.clusters:
            raise RuntimeError(
                "The clusters have changed since the initial fit. Cannot resume."
            )

        # Step 3: Restore iteration and selected clusters
        self.curr_iteration = self.resume_at_iteration - 1
        self._selected_cluster_ids = list(
            self.logger.fetch_values("selected_cluster_id")
        )
        directories_to_delete.append(self.logger.log_dir / "selected_cluster_id.npy")
        self._selected_cluster_ids = self._selected_cluster_ids[
            : self.resume_at_iteration
        ]
        for iteration, cluster_id in enumerate(self._selected_cluster_ids):
            self.logger.log_metrics({"selected_cluster_id": cluster_id}, step=iteration)

        # Step 4: Get remaining information for logger
        for k in [
            "fast_stop_iteration",
            "fast_stop_cluster_id",
            "feature_level_iteration",
            "feature_level_none_non-inferior_iteration",
            "feature_level_evaluated_features",
            "fast_stop_evaluated_clusters",
        ]:
            values = self.logger.fetch_values(k)
            if values is None:
                continue
            if not hasattr(values, "__len__"):
                values = [values]
            if k == "fast_stop_cluster_id":
                for cluster_id in [
                    v for v in values if v in self._selected_cluster_ids
                ]:
                    self.logger.log_metrics({k: cluster_id})
            elif k in [
                "fast_stop_iteration",
                "feature_level_iteration",
                "feature_level_none_non-inferior_iteration",
            ]:
                for iteration in [v for v in values if v < self.resume_at_iteration]:
                    self.logger.log_metrics({k: iteration})
            elif k == "fast_stop_evaluated_clusters":
                fast_stop_iterations = self.logger.fetch_values("fast_stop_iteration")
                number_of_fast_stop_iterations = (
                    0
                    if fast_stop_iterations is None
                    else (
                        1
                        if not hasattr(fast_stop_iterations, "__len__")
                        else len(fast_stop_iterations)
                    )
                )
                for n_clusters in values[:number_of_fast_stop_iterations]:
                    self.logger.log_metrics({k: n_clusters})
            elif k == "feature_level_evaluated_features":
                feature_level_iterations = self.logger.fetch_values(
                    "feature_level_iteration"
                )
                number_of_feature_level_iterations = (
                    0
                    if feature_level_iterations is None
                    else (
                        1
                        if not hasattr(feature_level_iterations, "__len__")
                        else len(feature_level_iterations)
                    )
                )
                for n_features in values[:number_of_feature_level_iterations]:
                    self.logger.log_metrics({k: n_features})
            else:
                raise ValueError(f"Unknown key '{k}' in restore_state.")

            directories_to_delete.append(self.logger.log_dir / f"{k}.npy")

        # Step 5: Restore current clusters
        final_clusters = self.logger.fetch_object("final_clusters")
        missing_clusters = set(final_clusters.keys()) - set(self.clusters.keys())
        clusters_to_add = missing_clusters.intersection(self._selected_cluster_ids)
        for cluster_id in clusters_to_add:
            new_cluster = final_clusters[cluster_id].copy()
            assert len(new_cluster) == 1
            feature = new_cluster[0]
            for k in self.clusters.keys():
                if feature in self.clusters[k]:
                    self.clusters[k].remove(feature)
                    break
            self.clusters[cluster_id] = new_cluster

        # Step 6: Remaining data to delete
        for d in [
            "test_idx.npy",
            "train_val_idx.npy",
            "test_bootstrap_indices.npy",
            "status.txt",
            "feature_names_out.pkl",
            "fs_runtime.npy",
            "final_clusters.pkl",
        ]:
            directories_to_delete.append(self.logger.log_dir / d)

        # Delete directories/files
        for d in directories_to_delete:
            if d.exists():
                if d.is_dir():
                    shutil.rmtree(d)
                else:
                    d.unlink()

        # Note: Cluster priorities cannot be restored, but this should not be a big issue.

    def _validate_fit_input(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        """
        Validates the input data for fitting.
        :param X: Pandas DataFrame with shape (num_samples, num_features). Fixed features must be present in columns.
        :param y: Pandas Series or numpy array with shape (num_samples,)
        :return:
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame")
        if not isinstance(y, (pd.Series, np.ndarray)):
            raise ValueError("y must be a pandas Series or numpy array")
        if isinstance(y, pd.Series):
            y = y.values
        y = y.ravel()

        features = X.columns.tolist()
        if not set(self.fixed_features).issubset(set(features)):
            raise ValueError("Some fixed_features are not present in X columns.")

        if len(features) - len(self.fixed_features) < self.n_features_to_select:
            raise ValueError(
                "n_features_to_select is larger than the number of available features after accounting for fixed_features."
            )

        return X, y

    def _validate_clusters(self, X: pd.DataFrame, y: np.ndarray):
        """
        Validates that the clusters and fixed features are compatible with the input data.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :return: X, y
        """
        all_cluster_features = [f for group in self.clusters.values() for f in group]
        if not set(self.fixed_features).isdisjoint(all_cluster_features):
            raise ValueError("fixed_features and features in clusters must be disjoint")

        expected_features = []
        expected_features.extend(self.fixed_features)
        expected_features.extend(all_cluster_features)

        if set(X.columns).issuperset(expected_features):
            X = X.loc[:, expected_features]
        else:
            raise ValueError(
                "The columns in X must be a superset of the expected features. The following are missing: {}".format(
                    set(expected_features) - set(X.columns)
                )
            )

        return X, y

    def _prepare_cv(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Prepares the data splits for cross-validation.
        :param X:
        :param y:
        :return:
        """
        if self.cv is not None:
            if isinstance(self.cv, list):
                cv = self.cv  # list(check_cv(self.cv, y, classifier=is_classifier(self.estimator_name)).split(X, y))
            else:
                cv = list(self.cv.split(X, y))
        else:
            raise ValueError("cv must be provided.")
        return cv

    def _has_finished(self) -> bool:
        """
        Checks if the desired number of features has been selected.
        :return: True iff the selection is complete.
        """
        return self._currently_selected_features() == self.n_features_to_select

    def _currently_selected_features(self) -> int:
        """
        Computes the number of currently selected features (excluding fixed features).
        :return: int: Number of currently selected features.
        """
        return len(self.get_support()) - len(self.fixed_features)

    def _run_hpo_warmup(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        current_features: list[str],
        cv: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """
        Runs warm-up hyperparameter optimization to gather starting points for the current iteration.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :param current_features: List of feature names to use for HPO warm-up
        :param cv: List of (train_idx, val_idx) tuples for cross-validation
        :return: None. Everything is logged via self.logger.
        """
        for fold_id, (train_idx, _) in enumerate(cv):
            # print(f"[Iteration {iteration}] Fold {fold_id}")
            # print(
            #     f"Memory usage before fold {fold_id}: {psutil.Process(os.getpid()).memory_info().rss / 1e6:.2f} MB")
            self._console_log(
                "Starting WarmUp", fold_id=fold_id, method_name="_run_hpo_warmup"
            )
            automl_ws = get_automl_with_registered_models(
                self.automl_ws_settings["estimator_list"]
            )
            warmup_start_time = time.perf_counter()
            automl_ws.fit(
                X.iloc[train_idx].loc[:, current_features],
                y[train_idx],
                **self.automl_ws_settings,
                log_file_name=self._get_automl_logdir(
                    fold_id, filename="automl_warmup"
                ),
            )
            warmup_end_time = time.perf_counter()
            warmup_duration = warmup_end_time - warmup_start_time
            n_trials = automl_ws._search_states[self.estimator_name].total_iter
            curr_metrics = {
                "n_trials": n_trials,
                "duration": warmup_end_time - warmup_start_time,
            }

            logs_parent_key = f"warmup/{self.curr_iteration}/{fold_id}"
            self.logger.save_object(
                f"{logs_parent_key}/starting_points",
                automl_ws.best_config_per_estimator,
            )
            self.logger.save_object(
                f"{logs_parent_key}/best_config", automl_ws.best_config
            )
            self.logger.log_metrics(
                flatten_dict(curr_metrics, parent_key=logs_parent_key)
            )
            self._console_log(
                f"WarmUp done - {n_trials} Trials in {warmup_duration} seconds.",
                fold_id=fold_id,
                method_name="_run_hpo_warmup",
            )

    def _console_log(
        self,
        msg: str,
        level: int = logging.DEBUG,
        fold_id: Optional[int] = None,
        method_name: Optional[str] = None,
    ):
        prefix = ""
        prefix += f"[{method_name}]" if method_name is not None else ""
        prefix += f"[Iteration {self.curr_iteration + 1}]"
        prefix += f"[Fold {fold_id + 1}]" if fold_id is not None else ""
        logging.log(level, f"{prefix} {msg}")

    def _run_hpo(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        current_features: list[str],
        cv: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """
        Runs hyperparameter optimization for the current iteration. The optimal hyperparameters are saved via self.logger.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :param current_features: List of feature names to use for HPO.
        :param cv: List of (train_idx, val_idx) tuples for cross-validation.
        :return: None. Everything is logged via self.logger.
        """
        for fold_id, (train_idx, _) in enumerate(cv):
            self._console_log("Starting HPO", fold_id=fold_id, method_name="_run_hpo")
            automl = get_automl_with_registered_models(
                self.automl_settings["estimator_list"]
            )
            starting_points = self.logger.fetch_object(
                f"warmup/{self.curr_iteration}/{fold_id}/starting_points"
            )
            if starting_points is not None:
                self._console_log(
                    "Using starting_points", fold_id=fold_id, method_name="_run_hpo"
                )
            elif starting_points is None and self.warm_starts:
                raise RuntimeError(
                    f"Warm starts are enabled, but no starting points found under 'warmup/{self.curr_iteration}/{fold_id}/starting_points'"
                )
            hpo_start_time = time.perf_counter()
            automl.fit(
                X.iloc[train_idx].loc[:, current_features],
                y[train_idx],
                **self.automl_settings,
                starting_points=starting_points,
                log_file_name=self._get_automl_logdir(
                    fold_idx=fold_id, filename="automl_hpo"
                ),
            )
            hpo_end_time = time.perf_counter()
            hpo_duration = hpo_end_time - hpo_start_time
            n_trials = automl._search_states[self.estimator_name].total_iter

            curr_metrics = {"n_trials": n_trials, "duration": hpo_duration}
            self._console_log(
                f"HPO done - {n_trials} Trials in {hpo_duration} seconds.",
                fold_id=fold_id,
                method_name="_run_hpo",
            )
            logs_parent_key = f"hpo/{self.curr_iteration}/{fold_id}"
            self.logger.log_metrics(
                flatten_dict(curr_metrics, parent_key=logs_parent_key)
            )
            self.logger.save_object(
                f"hpo/{self.curr_iteration}/{fold_id}/best_config", automl.best_config
            )
            self.logger.save_object(
                f"hpo/{self.curr_iteration}/{fold_id}/estimator",
                clone(automl.model.estimator),
            )

    def _get_automl_logdir(self, fold_idx: int, filename: str) -> Optional[str]:
        """
        Gets the AutoML log directory for the current iteration and fold.
        :param fold_idx: Index of the fold.
        :param filename: Name of the AutoML log file. ".log" will be appended automatically.
        :return: Optional[str]: Path to the AutoML log directory, or None if not set. Example: "<automl_log_dir>/0/0/<filename>.log"
        """
        if self.automl_log_dir is not None:
            curr_log_dir = (
                self.automl_log_dir
                / str(self.curr_iteration)
                / str(fold_idx)
                / f"{filename}.log"
            )
            curr_log_dir.parent.mkdir(parents=True, exist_ok=True)
            curr_log_dir = str(curr_log_dir)
        else:
            curr_log_dir = None
        return curr_log_dir

    def _get_estimator_and_fit_kwargs(
        self,
        cluster_id: Optional[int | str],
        fold_id: int,
        use_baseline_est: bool = False,
    ):
        """
        Gets the estimator and fit kwargs for the current iteration, cluster, and fold.
        If hpo_mode is 'per_iteration', the pre-optimized estimator is fetched from the logger and will be used.
        If use_baseline_est is True, the baseline config will be used.
        Otherwise, a new estimator is created:
        If hpo_mode is 'per_feature_set', the automl_settings are used as fit kwargs.
        If hpo_mode is 'off', no fit kwargs are used, and a standard estimator with default config is created.
        :param cluster_id: ID of the cluster being evaluated.
        :param fold_id: ID of the fold being evaluated.
        :param use_baseline_est: Whether to use the baseline estimator.
        :return: scikit-learn-like estimator (scikit-learn or AutoML) and fit kwargs (dict)
        """
        fit_kwargs = {}
        if self.hpo_mode == "per_iteration":
            est = self.logger.fetch_object(
                f"hpo/{self.curr_iteration}/{fold_id}/estimator"
            )
        elif use_baseline_est:
            if self.hpo_mode == "off":
                # Without HPO there is no optimized baseline config; the baseline
                # estimator is simply the default-config estimator.
                est = get_sklearn_estim(
                    estimator_name=self.estimator_name,
                    task=self.task,
                    best_flaml_config=None,
                )
            else:
                best_config = self.logger.fetch_object(
                    f"training/{self.curr_iteration}/baseline/{fold_id}/best_config"
                )
                if best_config is None:
                    raise RuntimeError(
                        f"use_baseline_est==True, but no pre-optimized config found under 'training/{self.curr_iteration}/baseline/{fold_id}/best_config'"
                    )
                est = get_sklearn_estim(
                    estimator_name=self.estimator_name,
                    task=self.task,
                    best_flaml_config=best_config,
                )
        else:
            est = None
        if est is None:
            if self.hpo_mode == "per_iteration" or use_baseline_est:
                raise RuntimeError(
                    f"hpo_mode is 'per_iteration' or use_baseline_est==True, but no pre-optimized estimator found under 'hpo/{self.curr_iteration}/{fold_id}/estimator' or 'training/{self.curr_iteration}/baseline/{fold_id}/best_config'"
                )
            elif self.hpo_mode == "off":
                est = get_sklearn_estim(
                    self.estimator_name, task=self.task, best_flaml_config=None
                )
            else:  # self.hpo_mode == 'per_feature_set'
                fit_kwargs = self.automl_settings.copy()
                if self.automl_log_dir is not None:
                    if cluster_id is not None:
                        curr_log_dir = (
                            self.automl_log_dir
                            / str(self.curr_iteration)
                            / str(cluster_id)
                            / str(fold_id)
                            / "automl_hpo.log"
                        )
                    else:
                        curr_log_dir = (
                            self.automl_log_dir
                            / str(self.curr_iteration)
                            / str(fold_id)
                            / "automl_hpo.log"
                        )
                    curr_log_dir.parent.mkdir(parents=True, exist_ok=True)
                    fit_kwargs["log_file_name"] = str(curr_log_dir)
                fit_kwargs["starting_points"] = self.logger.fetch_object(
                    f"warmup/{self.curr_iteration}/{fold_id}/starting_points"
                )
                if self.warm_starts and fit_kwargs["starting_points"] is None:
                    raise RuntimeError(
                        f"Warm starts are enabled, but no starting points found under 'warmup/{self.curr_iteration}/{fold_id}/starting_points'"
                    )
                est = get_automl_with_registered_models(
                    self.automl_settings["estimator_list"]
                )
        else:
            self._console_log(
                "Using pre-optimized estimator",
                fold_id=fold_id,
                method_name="_evaluate_cluster",
            )

        return est, fit_kwargs

    @staticmethod
    def _candidate_log_key(candidate: int | str) -> str:
        """
        Logger path segment for a candidate. Cluster ids (int) and feature names (str)
        share the logger namespace, so feature names are prefixed: an int-like feature
        name (e.g. "57" on the year dataset) would otherwise collide with a cluster id
        and corrupt the fetched score arrays. The reserved sentinel "baseline" passes
        through unchanged.
        :param candidate: Cluster id (int), feature name (str), or "baseline".
        :return: Collision-free path segment.
        """
        return (
            f"feature_{candidate}"
            if isinstance(candidate, str) and candidate != "baseline"
            else str(candidate)
        )

    def _evaluate_cluster(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        current_features: list[str],
        cv: list[tuple[np.ndarray, np.ndarray]],
        cluster_id: int | str,
        use_baseline_est: bool = False,
    ) -> None:
        """
        Evaluates a feature cluster by training and validating the estimator on the given features.
        Logs training and validation metrics via self.logger.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :param current_features: List of feature names to use for evaluation.
        :param cv: List of (train_idx, val_idx) tuples for cross-validation.
        :param cluster_id: ID of the cluster being evaluated (only needed for logging purposes).
        :param use_baseline_est: Whether to use the baseline estimator configuration.
        :return: None. Everything is logged via self.logger.
        """
        log_key = self._candidate_log_key(cluster_id)
        fold_priorities = []
        for fold_id, (train_idx, val_idx) in enumerate(cv):
            est, fit_kwargs = self._get_estimator_and_fit_kwargs(
                cluster_id, fold_id, use_baseline_est=use_baseline_est
            )
            fit_start_time = time.perf_counter()
            est.fit(
                X.iloc[train_idx].loc[:, current_features], y[train_idx], **fit_kwargs
            )
            fit_end_time = time.perf_counter()
            training_metrics = {"duration": fit_end_time - fit_start_time}

            if isinstance(est, AutoML):
                self.logger.save_object(
                    f"training/{self.curr_iteration}/{log_key}/{fold_id}/best_config",
                    est.best_config,
                )
                training_metrics["n_trials"] = est._search_states[
                    self.estimator_name
                ].total_iter
                est = est.model.estimator

            validation_metrics = evaluate_on_test_set(
                est,
                X.iloc[val_idx].loc[:, current_features],
                y[val_idx],
                scoring=self.metrics,
                bootstrap_sample_size=self.bootstrap_sample_size,
                test_set_bootstrap=True,
                bootstrap_indices=self.bootstrap_indices[fold_id]
                if self.bootstrap_indices is not None
                else None,
            )

            fold_priorities.append(self._aggregate(validation_metrics[self.scoring]))

            self.logger.log_metrics(
                flatten_dict(
                    training_metrics,
                    parent_key=f"training/{self.curr_iteration}/{log_key}/{fold_id}",
                )
            )

            self.logger.log_metrics_array(
                flatten_dict(
                    validation_metrics,
                    parent_key=f"validation/{self.curr_iteration}/{log_key}",
                )
            )

        # Candidate priority: single fold -> that fold's aggregate (original behavior);
        # multiple folds -> worst fold (consistent with the all-folds-must-pass NI rule).
        self._cluster_priorities[cluster_id] = min(fold_priorities)

    def _aggregate(self, arr: np.ndarray) -> np.floating[Any]:
        return aggregate(self.aggregation_mode, arr)

    def _copy_results_and_objects(self, source: str, dest: str) -> None:
        """
        Logging helper to copy all metrics and objects from source to dest in the logger.
        :param source: Source key.
        :param dest: Destination key.
        :return: None
        """
        self.logger.log_metrics_array(
            flatten_dict(self.logger.fetch_all_values(source), parent_key=dest)
        )
        self.logger.copy_all_objects(source, dest)

    def _create_baseline(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        current_features: list[str],
        cv: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """
        For the first iteration (self.curr_iteration == 0), creates validation results with all existing features.
        For subsequent iterations, it is not necessary to recompute the results.
        Instead, the already logged results for that feature set from the previous iteration are taken.
        :param X: Pandas DataFrame with shape (num_samples, num_features). Only used if self.curr_iteration == 0.
        :param y: Numpy array with shape (num_samples,). Only used if self.curr_iteration == 0.
        :param cv: List of (train_idx, val_idx) tuples for cross-validation.
        :return: None. Everything is logged via self.logger.
        """
        last_selected_key = (
            self._candidate_log_key(self._selected_cluster_ids[-1])
            if len(self._selected_cluster_ids) > 0
            else None
        )
        if len(self._selected_cluster_ids) > 0 and (
            self.logger.has_key(
                f"training/{self.curr_iteration - 1}/{last_selected_key}",
                strict=False,
            )
            or self.logger.has_key(
                f"validation/{self.curr_iteration - 1}/{last_selected_key}",
                strict=False,
            )
        ):
            self._console_log(
                "Baseline results already exist from previous iteration, copying to current iteration.",
                method_name="_create_baseline",
            )
            # copy previous best results to current iteration (-> serves as baseline for current iteration)
            # no need to recompute / re-evaluate
            for s in ["training", "validation"]:
                source = f"{s}/{self.curr_iteration - 1}/{last_selected_key}"
                dest = f"{s}/{self.curr_iteration}/baseline"
                self._copy_results_and_objects(source, dest)
        else:
            self._console_log(
                "Creating baseline results by evaluating all current features.",
                method_name="_create_baseline",
            )
            self._evaluate_cluster(X, y, current_features, cv, cluster_id="baseline")

    def _evaluate_feature(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        current_features: list[str],
        cv: list[tuple[np.ndarray, np.ndarray]],
        feature_name: str,
    ) -> None:
        """
        Evaluates a single feature by training and validating the estimator on the given features.
        Logs training and validation metrics via self.logger.
        In this case, feature_name (str) is used as cluster_id (otherwise normally int) for logging purposes.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :param current_features: List of feature names to use for evaluation.
        :param cv: List of (train_idx, val_idx) tuples for cross-validation.
        :param feature_name: Name of the feature being evaluated.
        :return: None. Everything is logged via self.logger.
        """
        self._evaluate_cluster(
            X, y, current_features, cv, cluster_id=feature_name, use_baseline_est=True
        )

    def _get_cluster_queue(self):
        """
        Get the clusters that are still available for selection (deletion for 'backward', addition for 'forward' mode), ordered by priority.
        The priority is determined by the aggregated primary metric scores from previous evaluations.
        The initial priority is np.inf for all clusters, fostering exploration.
        :return: dict: Remaining clusters ordered by priority (highest priority first).
        """
        # Filter out already selected clusters
        remaining_clusters = {
            k: v
            for k, v in self.clusters.items()
            if k not in self._selected_cluster_ids
        }

        # Sort by priority (descending: higher priority first)
        sorted_items = sorted(
            remaining_clusters.items(),
            key=lambda item: self._cluster_priorities.get(item[0], np.inf),
            # default priority np.inf -> foster exploration
            reverse=True,
        )

        # Preserve ordering by constructing a new dict
        return dict(sorted_items)

    def _get_best_cluster(self, cluster_ids: list[int | str]) -> int | str:
        """
        Select the best cluster based on the primary metric.
        :param cluster_ids: Cluster ids to consider. Can also include feature names (str) in case of feature-level testing.

        :return: Best cluster id (int) or feature name (str)
        """

        # remove cluster_ids that would violate selection size
        cluster_ids = [
            cid for cid in cluster_ids if not self._would_violate_selection_size(cid)
        ]

        score_dict = self.logger.fetch_all_values(f"validation/{self.curr_iteration}")

        # filter for primary metric
        score_dict = {
            cluster_id: score_dict[self._candidate_log_key(cluster_id)][self.scoring]
            for cluster_id in cluster_ids
        }

        # Aggregate scores per cluster
        score_dict = {
            cluster_id: self._aggregate(scores)
            for cluster_id, scores in score_dict.items()
        }

        # Get cluster with best (=highest) aggregated score
        # If multiple clusters have the same best score, choose one randomly
        best_score = max(score_dict.values())
        cluster_candidates = [
            cluster_id
            for cluster_id, score in score_dict.items()
            if score == best_score
        ]
        cluster_candidate = random.choice(cluster_candidates)

        return cluster_candidate

    @staticmethod
    def _non_inferior(
        baseline_scores: np.ndarray, test_scores: np.ndarray, margin: float, beta: float
    ) -> bool:
        """
        Backward-compatible wrapper around feature_selection.stat_tests.non_inferiority_test
        with the original CSFS criterion (one-sided lower percentile-bootstrap bound).
        :param baseline_scores: Array of baseline scores.
        :param test_scores: Array of test scores.
        :param margin: Non-inferiority margin.
        :param beta: Significance level.
        :return: True if non-inferiority is established, False otherwise.
        """
        return non_inferiority_test(
            baseline_scores,
            test_scores,
            margin=margin,
            alpha=beta,
            method="bootstrap_quantile",
        ).non_inferior

    def _update_anchor(self) -> None:
        """
        Maintain the non-inferiority anchor for the 'original'/'best' modes (no-op for
        'moving'). Must be called once per iteration, after the iteration baseline has
        been created. The first call captures the original full-feature baseline; for
        'best' (high-water mark) the anchor is subsequently ratcheted up whenever the
        current set's aggregated validation score exceeds it - never down, which is what
        bounds cumulative drift. The current set's scores live under the iteration
        baseline (it is the previous iteration's selected set carried over).

        Anchor and candidate score arrays share the run's fixed bootstrap indices
        (see fit()), so they stay paired and shape-compatible for the NI test.
        """
        if self.ni_anchor == "moving":
            return
        baseline_score_array = self.logger.fetch_values(
            f"validation/{self.curr_iteration}/baseline/{self.scoring}"
        )
        if baseline_score_array is None:
            # No baseline for this iteration (e.g. an end-of-run edge state): nothing to
            # anchor against, so keep the prior anchor. The NI test falls back to the
            # moving baseline only if no anchor was ever captured (see _run_non_inferiority_test).
            return
        if self._anchor_scores is None:
            self._anchor_scores = baseline_score_array
        elif self.ni_anchor == "best" and self._aggregate(
            baseline_score_array
        ) > self._aggregate(self._anchor_scores):
            self._anchor_scores = baseline_score_array

    def _run_non_inferiority_test(
        self, candidate_key: int | str, n_comparisons: int
    ) -> NonInferiorityResult:
        """
        Perform the configured one-sided non-inferiority test of a candidate (cluster id or
        feature name) against the reference set selected by ``ni_anchor`` and log the test
        diagnostics.
        :param candidate_key: ID of the cluster (int) or name of the feature (str) to test.
            Must already have been evaluated in the current iteration.
        :param n_comparisons: Size of the comparison family in the current iteration
            (used for the multiplicity adjustment of the significance level).
        :return: NonInferiorityResult with the decision and test diagnostics.
        """
        # 'moving': previous iteration's set (the logged baseline). 'original'/'best':
        # the maintained anchor, which enforces non-inferiority of the cumulative set.
        if self.ni_anchor == "moving" or self._anchor_scores is None:
            baseline_score_array = self.logger.fetch_values(
                f"validation/{self.curr_iteration}/baseline/{self.scoring}"
            )
        else:
            baseline_score_array = self._anchor_scores
        candidate_score_array = self.logger.fetch_values(
            f"validation/{self.curr_iteration}/{self._candidate_log_key(candidate_key)}/{self.scoring}"
        )

        if self.n_val_folds == 1:
            result = non_inferiority_test(
                baseline_score_array,
                candidate_score_array,
                margin=self.tolerance_margin,
                alpha=self.beta,
                method=self.ni_test_method,
                margin_mode=self.margin_mode,
                n_comparisons=n_comparisons,
                alpha_adjustment=self.alpha_adjustment,
            )
        else:
            result = self._foldwise_non_inferiority_test(
                baseline_score_array, candidate_score_array, n_comparisons, candidate_key
            )

        self.logger.log_metrics(
            {
                f"non_inferiority/{self.curr_iteration}/{self._candidate_log_key(candidate_key)}/{k}": v
                for k, v in {
                    "non_inferior": int(result.non_inferior),
                    "p_value": result.p_value,
                    "lower_bound": result.lower_bound,
                    "margin": result.margin,
                    "alpha": result.alpha,
                    "n_samples": result.n_samples,
                }.items()
            }
        )
        self._console_log(
            f"Non-inferiority test ({result.method}) for candidate '{candidate_key}': "
            f"non_inferior={result.non_inferior}, p_value={result.p_value:.4g}, "
            f"lower_bound={result.lower_bound:.4g}, margin={result.margin:.4g}, "
            f"alpha={result.alpha:.4g}"
        )
        return result

    def _foldwise_non_inferiority_test(
        self,
        baseline_score_array: np.ndarray,
        candidate_score_array: np.ndarray,
        n_comparisons: int,
        candidate_key: int | str,
    ) -> NonInferiorityResult:
        """
        Environment-robust non-inferiority: the pooled score arrays consist of
        n_val_folds consecutive blocks of length bootstrap_sample_size (one per
        validation window, in fold order - see _evaluate_cluster). The NI test is run
        per window and the candidate is declared non-inferior only if EVERY window
        passes. Rejecting all fold-level null hypotheses at level alpha is an
        intersection-union test, so the combined test has level alpha without any
        additional multiplicity adjustment across folds. Diagnostics are combined
        conservatively (worst fold): p_value = max, lower_bound = min; per-fold lower
        bounds are logged under non_inferiority/<iter>/<candidate>/fold_<i>/.
        """
        b = self.bootstrap_sample_size
        expected = self.n_val_folds * b
        if len(baseline_score_array) != expected or len(candidate_score_array) != expected:
            raise ValueError(
                f"Fold-wise NI test expected pooled score arrays of length "
                f"{self.n_val_folds} folds x {b} bootstrap samples = {expected}, got "
                f"baseline={len(baseline_score_array)}, candidate={len(candidate_score_array)}."
            )
        fold_results = []
        for i in range(self.n_val_folds):
            fold_results.append(
                non_inferiority_test(
                    baseline_score_array[i * b : (i + 1) * b],
                    candidate_score_array[i * b : (i + 1) * b],
                    margin=self.tolerance_margin,
                    alpha=self.beta,
                    method=self.ni_test_method,
                    margin_mode=self.margin_mode,
                    n_comparisons=n_comparisons,
                    alpha_adjustment=self.alpha_adjustment,
                )
            )
        self.logger.log_metrics(
            {
                f"non_inferiority/{self.curr_iteration}/{self._candidate_log_key(candidate_key)}/fold_{i}/{k}": v
                for i, r in enumerate(fold_results)
                for k, v in {
                    "non_inferior": int(r.non_inferior),
                    "p_value": r.p_value,
                    "lower_bound": r.lower_bound,
                    "margin": r.margin,
                }.items()
            }
        )
        worst = min(fold_results, key=lambda r: r.lower_bound)
        return NonInferiorityResult(
            non_inferior=all(r.non_inferior for r in fold_results),
            p_value=max(r.p_value for r in fold_results),
            lower_bound=worst.lower_bound,
            margin=worst.margin,
            alpha=worst.alpha,
            n_samples=b,
            method=f"{worst.method} (x{self.n_val_folds} folds, intersection-union)",
        )

    def _cluster_non_inferior(self, cluster_id: int) -> bool:
        """
        Perform a one-sided non-inferiority test for a cluster.
        The comparison family for multiplicity adjustment consists of all clusters
        remaining in the queue of the current iteration.
        :param cluster_id: ID of the cluster to test. Must already have been evaluated.
        :return: True if non-inferiority is established, False otherwise.
        """
        n_comparisons = max(1, len(self._get_cluster_queue()))
        return self._run_non_inferiority_test(cluster_id, n_comparisons).non_inferior

    def _feature_non_inferior(self, feature_name: str) -> bool:
        """
        Perform a one-sided non-inferiority test for a single feature.
        The comparison family for multiplicity adjustment consists of all features in
        multi-feature clusters of the queue (the candidates of feature-level testing).
        :param feature_name: Name of the feature to test. Must already have been evaluated.
        :return: True if non-inferiority is established, False otherwise.
        """
        n_comparisons = max(
            1,
            sum(
                len(cluster)
                for cluster in self._get_cluster_queue().values()
                if len(cluster) > 1
            ),
        )
        return self._run_non_inferiority_test(feature_name, n_comparisons).non_inferior

    def _would_violate_selection_size(
        self, cluster_id: int | str, n_features_removed: Optional[int] = None
    ) -> bool:
        """
        Check if the selected cluster can be safely removed/added.
        If we would over-/undershoot self.n_clusters_to_select, it cannot be safely removed.
        :param cluster_id: ID of the cluster to check (int) or feature name (str).
        :param n_features_removed: Override for the number of features affected; used by
            the collapse tier, which removes len(cluster)-1 features instead of all.
        :return: False if can be safely removed/added, True if would violate selection size.
        """
        cluster_size = (
            n_features_removed
            if n_features_removed is not None
            else (len(self.clusters[cluster_id]) if isinstance(cluster_id, int) else 1)
        )
        new_selected_feature_count = (
            self._currently_selected_features() - cluster_size
            if self.direction == "backward"
            else self._currently_selected_features() + cluster_size
        )

        if (
            self.direction == "backward"
            and new_selected_feature_count < self.n_features_to_select
        ):
            # We would undershoot
            return True

        if (
            self.direction == "forward"
            and new_selected_feature_count > self.n_features_to_select
        ):
            # We would overshoot
            return True

        return False

    def _add_cluster(self, origin_cluster_id: int, feature_name: str) -> int:
        """
        Take a feature from an existing origin cluster and create a new cluster with just this feature.
        :param origin_cluster_id: ID of the cluster from which to take the feature.
        :param feature_name: Name of the feature to create a new cluster with.
        :return: ID of the new cluster
        """
        if feature_name not in self.clusters[origin_cluster_id]:
            raise ValueError(
                f"Feature {feature_name} not in cluster {origin_cluster_id}"
            )
        if len(self.clusters[origin_cluster_id]) == 1:
            raise ValueError(
                f"Cluster {origin_cluster_id} only contains one feature, cannot split further."
            )
        new_cluster_id = max(self.clusters.keys()) + 1
        self.clusters[new_cluster_id] = [feature_name]
        self.clusters[origin_cluster_id].remove(feature_name)

        # copy logged results from origin cluster to new cluster for current iteration
        for s in ["training", "validation"]:
            source = f"{s}/{self.curr_iteration}/{feature_name}"
            dest = f"{s}/{self.curr_iteration}/{new_cluster_id}"
            self._copy_results_and_objects(source, dest)

        return new_cluster_id

    def _run_collapse_tier(self, X: pd.DataFrame, y: np.ndarray) -> Optional[int]:
        """
        Collapse tier of the candidate ladder (between cluster-level and feature-level
        testing, direction='backward' only): for each multi-feature cluster C whose
        wholesale removal was not non-inferior, test removing C minus a representative
        (the cluster medoid) in a single non-inferiority test. If it passes, C is
        collapsed to its representative in one iteration instead of len(C)-1
        feature-level iterations. First-acceptance applies, consistent with fast_mode.

        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :return: ID of the cluster to remove (the split-off remainder C minus the
            representative), or None if no collapse candidate was non-inferior.
        """
        # The queue is stable within this tier: clusters are only mutated on acceptance,
        # after which we return immediately.
        queue = self._get_cluster_queue()
        candidates = {
            cluster_id: cluster
            for cluster_id, cluster in queue.items()
            if len(cluster) > 1
            and not self._would_violate_selection_size(
                cluster_id, n_features_removed=len(cluster) - 1
            )
        }
        if not candidates:
            return None

        self._console_log(
            f"No cluster was non-inferior, entering collapse-level testing of "
            f"{len(candidates)} multi-feature clusters."
        )
        self.logger.log_metrics({"collapse_level_iteration": self.curr_iteration})

        evaluated = 0
        for cluster_id, cluster in candidates.items():
            representative = self._cluster_representative(X, y, cluster)
            candidate_key = f"collapse_{cluster_id}"
            current_features = self._get_current_features(
                clusters_under_test=queue,
                curr_selected_cluster_ids=self._selected_cluster_ids,
                curr_tested_cluster_id=cluster_id,
                curr_tested_feature=None,
            )
            current_features = current_features + [representative]
            self._console_log(
                f"Collapse test for cluster {cluster_id}: keep representative "
                f"'{representative}', remove the other {len(cluster) - 1} features."
            )
            self._evaluate_cluster(
                X, y, current_features, self.cv, cluster_id=candidate_key,
                use_baseline_est=True,
            )
            evaluated += 1
            # candidate_key must not linger in the priority map used for queue ordering
            candidate_score = self._cluster_priorities.pop(candidate_key, None)

            non_inferior = self._run_non_inferiority_test(
                candidate_key, n_comparisons=max(1, len(candidates))
            ).non_inferior
            if non_inferior:
                remainder_cluster_id = self._split_cluster_remainder(
                    origin_cluster_id=cluster_id,
                    representative=representative,
                    results_key=candidate_key,
                )
                if candidate_score is not None:
                    self._cluster_priorities[remainder_cluster_id] = candidate_score
                self._console_log(
                    f"Collapse: cluster {cluster_id} collapsed to ['{representative}'], "
                    f"remainder split off as cluster {remainder_cluster_id} for removal."
                )
                self.logger.log_metrics({"collapse_origin_cluster_id": cluster_id})
                self.logger.log_metrics(
                    {"collapse_remainder_cluster_id": remainder_cluster_id}
                )
                self.logger.log_metrics({"collapse_evaluated_candidates": evaluated})
                return remainder_cluster_id

        self.logger.log_metrics({"collapse_evaluated_candidates": evaluated})
        return None

    def _cluster_representative(
        self, X: pd.DataFrame, y: np.ndarray, cluster: list[str]
    ) -> str:
        """
        Choose the representative of a cluster: the medoid, i.e. the member with the
        highest mean absolute correlation to the other members. Ties (always the case
        for two-feature clusters) are broken by the absolute correlation with y.
        :param X: Pandas DataFrame with shape (num_samples, num_features)
        :param y: Numpy array with shape (num_samples,)
        :param cluster: Feature names of the cluster.
        :return: Name of the representative feature.
        """
        corr = X.loc[:, cluster].corr().abs().fillna(0.0)
        centrality = (corr.sum(axis=1) - 1.0) / max(len(cluster) - 1, 1)
        best = centrality.max()
        tied = [f for f in cluster if np.isclose(centrality[f], best)]
        if len(tied) == 1:
            return tied[0]
        y_corr = {
            f: float(
                np.nan_to_num(np.corrcoef(X[f].to_numpy(dtype=float), y)[0, 1])
            )
            for f in tied
        }
        return max(tied, key=lambda f: abs(y_corr[f]))

    def _split_cluster_remainder(
        self, origin_cluster_id: int, representative: str, results_key: str
    ) -> int:
        """
        Split a cluster into the representative (which keeps the original cluster id,
        so the cluster stays in the queue as a singleton) and a new cluster holding all
        remaining members (returned, intended for removal). The evaluation results
        logged under results_key are copied to the new cluster id so that subsequent
        baseline creation finds them.
        :param origin_cluster_id: ID of the cluster to split.
        :param representative: Feature to keep in the original cluster.
        :param results_key: Logger key (within the current iteration) holding the
            evaluation results of the feature set without the remainder.
        :return: ID of the new remainder cluster.
        """
        members = self.clusters[origin_cluster_id]
        if representative not in members:
            raise ValueError(
                f"Feature {representative} not in cluster {origin_cluster_id}"
            )
        if len(members) == 1:
            raise ValueError(
                f"Cluster {origin_cluster_id} only contains one feature, cannot split."
            )
        new_cluster_id = max(self.clusters.keys()) + 1
        self.clusters[new_cluster_id] = [f for f in members if f != representative]
        self.clusters[origin_cluster_id] = [representative]

        for s in ["training", "validation"]:
            source = f"{s}/{self.curr_iteration}/{results_key}"
            dest = f"{s}/{self.curr_iteration}/{new_cluster_id}"
            self._copy_results_and_objects(source, dest)

        return new_cluster_id

    def describe_cv(self) -> str:
        """
        Describes the cross-validation splits used for logging purposes.
        :return: str: Description of the cross-validation splits.
        """
        if not isinstance(self.cv, list):
            raise ValueError(
                "cv must be a list of (train_idx, val_idx) tuples to describe."
            )
        if len(self.cv) > 1:
            string = f"Using {len(self.cv)}-fold cross-validation.\n"
        else:
            string = "Using a single train/validation split.\n"

        for fold in range(len(self.cv)):
            for split_idx, split_typ in zip(self.cv[fold], ["Train", "Val"]):
                if len(self.cv) > 1:
                    string += f"Fold {fold}:"
                string += f"{split_typ}: index=[{split_idx[0]}, {split_idx[-1]}]\n"
                string += f"{split_typ}: Datetime=[{self.datetimes.iloc[split_idx[0]]}, {self.datetimes.iloc[split_idx[-1]]}]\n"

        return string

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Only keeps the most important features. Fit must have been called before.
        :param X: Pandas DataFrame with the same features used for fitting.
        :return: DataFrame with unimportant features removed.
        """
        if not self._fit_successful:
            raise RuntimeError(
                "transform() called before fit() or fit() was not successful."
            )
        return X.loc[:, self.get_support()]

    def _update_support(self):
        """
        Updates the support_ attribute with the currently selected features.
        :return:
        """
        included_cluster_ids = (
            self._selected_cluster_ids
            if self.direction == "forward"
            else set(self.clusters.keys()) - set(self._selected_cluster_ids)
        )
        self.support_ = self.fixed_features + [
            _cluster_feature
            for _cluster_id in included_cluster_ids
            for _cluster_feature in self.clusters[_cluster_id]
        ]

    def get_support(self) -> list[str]:
        """
        Get the features that have been selected by the procedure.
        :return: List of most important feature names.
        """
        self._update_support()
        return self.support_

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """
        Alias for get_support().
        :param input_features: Ignored.
        :return: List of most important feature names.
        """
        return self.get_support()

    def _get_current_features(
        self,
        clusters_under_test: dict[int, list[str]],
        curr_selected_cluster_ids: Optional[list[int]],
        curr_tested_cluster_id: Optional[int],
        curr_tested_feature: Optional[str],
    ) -> list[str]:
        """
        Get the list of features to be used for training and evaluation.
        :param clusters_under_test: All remaining clusters that are still under test. Only needed in 'backward' mode.
        :param curr_selected_cluster_ids: List all already selected cluster ids. Only needed in 'forward' mode.
        :param curr_tested_cluster_id: ID of the cluster to be evaluated now.
        :param curr_tested_feature: Alternatively, name of the single feature to be evaluated now.
        :return: List of feature names to be used for training and evaluation. Fixed features are always included.
        """
        if curr_tested_cluster_id is not None and curr_tested_feature is not None:
            raise ValueError(
                "Either curr_tested_cluster_id or curr_tested_feature can be given, but not both."
            )
        if self.direction == "backward":  # The cluster is removed in the backward case
            current_clusters = clusters_under_test.copy()
            if curr_tested_cluster_id is not None:
                current_clusters.pop(curr_tested_cluster_id)
        # forward:
        elif curr_tested_cluster_id is None and curr_tested_feature is None:
            current_clusters = clusters_under_test.copy()  # first iteration, no cluster tested yet, start with all clusters for baseline
        else:
            # select all clusters that have already been added because they improved the score
            current_clusters = {
                _cluster_id: self.clusters[_cluster_id]
                for _cluster_id in curr_selected_cluster_ids
            }
            if curr_tested_cluster_id is not None:
                # add the current cluster that should be checked for score improvement
                current_clusters[curr_tested_cluster_id] = self.clusters[
                    curr_tested_cluster_id
                ]

        # current_clusters now contains the feature clusters being used for training in the remainder of this loop
        # Get a flat list of all features contained in these clusters:
        current_features = [
            _cluster_feature
            for _cluster in current_clusters.values()
            for _cluster_feature in _cluster
        ]

        if curr_tested_feature is not None:
            if self.direction == "forward":
                if curr_tested_feature not in current_features:
                    current_features.append(curr_tested_feature)
                else:
                    raise ValueError(
                        f"Feature {curr_tested_feature} already in current features, cannot add again."
                    )
            else:  # backward
                if curr_tested_feature in current_features:
                    current_features.remove(curr_tested_feature)
                else:
                    raise ValueError(
                        f"Feature {curr_tested_feature} not in current features, cannot remove."
                    )

        # If there are any fixed features excluded from the feature selection process,
        # but used anyway, these are added here:
        current_features.extend(self.fixed_features)

        return current_features


class SequentialFeatureSelector(OriginalSequentialFeatureSelector):
    """
    SequentialFeatureSelector wrapper that accepts estimator_name instead of estimator.
    """

    def __init__(
        self,
        estimator_name: str,
        n_features_to_select: int,
        datetimes: pd.Series,
        gap: pd.Timedelta,
        task: Literal["regression", "classification"],
        direction: Literal["forward", "backward"],
        automl_settings: Optional[dict] = None,
        tol: Optional[float] = None,
        scoring: Optional[str] = None,
        cv: Optional[list[tuple] | Any] = None,
        val_ratio: Optional[float] = None,
        n_jobs: Optional[int] = None,
    ):
        self.estimator_name: str = estimator_name
        self.task: Literal["regression", "classification"] = task
        self.automl_settings: Optional[dict] = automl_settings
        self.val_ratio = val_ratio
        self.datetimes = datetimes
        self.gap = gap

        if scoring == "neg_mse":
            scoring = "neg_mean_squared_error"
        elif scoring == "neg_mae":
            scoring = "neg_mean_absolute_error"
        elif scoring == "neg_rmse":
            scoring = "neg_root_mean_squared_error"
        elif scoring == "macro_f1":
            scoring = "f1_macro"
        elif scoring in ("accuracy", "balanced_accuracy"):
            pass  # sklearn scorer names match
        elif scoring is None:
            pass
        else:
            raise ValueError(f"Unsupported scoring metric: {scoring}")

        if cv is None:
            assert self.val_ratio is not None, (
                "If cv is not given, val_ratio must be provided to create a train/validation split."
            )
            assert self.datetimes is not None, (
                "If cv is not given, datetimes must be provided to create a train/validation split."
            )
            assert self.gap is not None, (
                "If cv is not given, gap must be provided to create a train/validation split."
            )
            train_val_indices = DataUtils.get_time_split_indices(
                datetimes=self.datetimes,
                gap=self.gap,
                split_ratio=(1 - self.val_ratio, self.val_ratio),
            )
            cv = [(train_val_indices[0], train_val_indices[1])]

        super().__init__(
            estimator=DummyRegressor(),  # Placeholder, will be replaced in fit()
            n_features_to_select=n_features_to_select,
            tol=tol,
            direction=direction,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
        )

    def fit(self, X, y=None, **fit_params):
        if self.automl_settings is None:
            self.estimator = get_sklearn_estim(
                estimator_name=self.estimator_name,
                task=self.task,
                best_flaml_config=None,
            )
        else:
            assert self.estimator_name in self.automl_settings["estimator_list"], (
                "estimator_name must be in automl_settings['estimator_list'] if automl_settings is given."
            )
            automl = get_automl_with_registered_models(
                models_to_register=self.automl_settings["estimator_list"]
            )
            automl.fit(X, y, **self.automl_settings)
            self.estimator = clone(automl.model.estimator)

        return super().fit(X, y, **fit_params)
