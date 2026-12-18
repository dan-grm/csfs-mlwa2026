import os
import shutil
import sys
import datetime
import json
import time
import logging
from dataclasses import dataclass
import torch
from pytorch_lightning import seed_everything
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from data.data_processing import DataFrameProcessor, DataUtils
from data.feature_names import get_features_by_tags
from data import get_dataset
from feature_selection.feature_selection import build_selector
from feature_selection.spec import (
    FeatureSelectionSpec,
    FSRunContext,
    NonInferioritySpec,
)
from feature_selection.frontier_sweep import run_frontier_sweep
from models.models import get_automl_with_registered_models, needs_cyclical_encoding
from training.logging import FSLogger
from utils.eval import evaluate_on_test_set, score_predictions  # , data_leakage
from utils.misc import limit_memory, flatten_dict
from config.constants import Constants
from config.provenance import code_version

# Create logging logger (not to be confused with FSLogger used for experiment artifact and results logging)
LOGLEVEL = "DEBUG"  # os.environ.get("LOGLEVEL", "INFO").upper()
root_logger = logging.getLogger()
root_logger.setLevel(LOGLEVEL)
if root_logger.hasHandlers():
    root_logger.handlers.clear()

# Formatter
formatter = logging.Formatter(
    fmt="%(asctime)s %(message)s", datefmt="%d.%m.%y %H:%M:%S"
)

# Console (stdout) handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
root_logger.addHandler(console_handler)

# Set torch matmul precision and limit memory usage
torch.set_float32_matmul_precision("high")

if torch.cuda.is_available():
    # print("Using GPU.")
    accelerator = "gpu"
    device = torch.device("cuda:0")
else:
    # print("Using CPU.")
    accelerator = "cpu"
    device = torch.device("cpu")


def transform_custom_params(params: dict) -> dict:
    """
    Transform custom params so FLAML gets {"domain": value} format,
    except for 'x_scaler' and 'y_transform', which remain unchanged.
    """
    exclude_keys = set()  # {"x_scaler", "y_transform"}
    transformed = {}

    for est_name, est_params in params.items():
        new_params = {}
        for key, value in est_params.items():
            if key in exclude_keys:
                new_params[key] = value
            else:
                new_params[key] = {"domain": value}
        transformed[est_name] = new_params

    return transformed


def resolve_auto_n_val_folds(
    non_inferiority_config: DictConfig | dict | None,
    datetimes_train_val: pd.Series,
) -> DictConfig | dict | None:
    """
    Resolve n_val_folds: "auto" (history-gated environment-robust validation). Multi-window
    NI gating only pays off once the training history spans at least one full seasonal
    period — below that, periodic features cannot be memorized year-over-year and the
    stricter all-window gate only loses power. K=3 at or above one seasonal_period, else K=1.
    Returns the config with n_val_folds resolved to an int (a plain dict when resolution
    happened; the input unchanged otherwise).
    """
    if (
        non_inferiority_config is None
        or non_inferiority_config.get("n_val_folds", None) != "auto"
    ):
        return non_inferiority_config
    seasonal_period = pd.to_timedelta(
        non_inferiority_config.get("seasonal_period", None) or "365D"
    )
    train_span = datetimes_train_val.max() - datetimes_train_val.min()
    resolved_k = 3 if train_span >= seasonal_period else 1
    logging.debug(
        f"n_val_folds='auto': train span {train_span} vs seasonal period "
        f"{seasonal_period} -> n_val_folds={resolved_k}."
    )
    if isinstance(non_inferiority_config, DictConfig):
        non_inferiority_config = OmegaConf.to_container(
            non_inferiority_config, resolve=True
        )
    else:
        non_inferiority_config = dict(non_inferiority_config)
    non_inferiority_config["n_val_folds"] = resolved_k
    return non_inferiority_config


def clustering_config_from_cfg(cfg: DictConfig) -> dict:
    """Map the experiment config's clustering block to create_feature_clusters kwargs."""
    clustering = cfg.feature_selection.clustering
    return {
        "clustering_method": clustering.method,
        "group_size": clustering.group_size,
        "distance": clustering.get("distance", None),
        "linkage_method": clustering.get("linkage", None),
        "edge_threshold": clustering.get("edge_threshold", None),
        "resolution": clustering.get("resolution", None),
        "distance_sample_size": clustering.get("distance_sample_size", None),
    }


def validate_experiment_args(cfg: DictConfig):
    """
    Validate experiment arguments.
    Reads values directly from nested Hydra DictConfig via attribute access.
    """

    # General required settings
    if cfg.name is None:
        raise ValueError("Experiment name must be specified.")

    # RE8 frontier sweep: a self-contained backward-elimination sweep (own repeated HPO,
    # own trajectory + test-curve output). It bypasses the normal single-budget FS/test-fit
    # validation below (which would e.g. reject SFS + per_iteration HPO); validate its own
    # required fields here and return.
    if cfg.feature_selection.get("sweep", None) == "full":
        if cfg.feature_selection.method not in ["SFS", "CSFS"]:
            raise ValueError(
                "feature_selection.sweep='full' requires method SFS or CSFS "
                f"(backward elimination); got {cfg.feature_selection.method}."
            )
        if cfg.feature_selection.direction != "backward":
            raise ValueError("feature_selection.sweep='full' requires direction 'backward'.")
        floor = cfg.feature_selection.n_features
        if floor is None or floor <= 0:
            raise ValueError("feature_selection.n_features (the sweep floor) must be positive.")
        n_repeats = cfg.feature_selection.get("n_repeats", None)
        if n_repeats is None or n_repeats <= 0:
            raise ValueError(
                "feature_selection.sweep='full' requires feature_selection.n_repeats > 0."
            )
        return

    if cfg.hpo.mode not in Constants.HPO_MODES:
        raise ValueError(
            f"Invalid HPO mode: {cfg.hpo.mode}. Must be in {Constants.HPO_MODES} or None."
        )

    if cfg.hpo.feature_level_mode != "off":
        raise NotImplementedError(
            f"HPO on feature level not yet supported. Must be 'off' for now, but got {cfg.hpo.feature_level_mode}."
        )


    if cfg.hpo.mode == "per_feature_set" and cfg.hpo.feature_level_mode != "off":
        raise ValueError(
            "When hpo.mode is 'per_feature_set', hpo.feature_level_mode must be 'off'."
        )

    # Feature selection



    if cfg.feature_selection.method == "CSFS":
        # Hydra-pipeline policy, not a fact about the method: the benchmark study
        # deliberately runs CSFS with hpo_mode='off'. Kept here rather than moved
        # into FeatureSelectionSpec for that reason.
        if cfg.hpo.mode not in ["per_iteration", "per_feature_set"]:
            raise NotImplementedError(
                f"HPO mode {cfg.hpo.mode} not yet supported for CSFS. Only 'per_iteration' and 'per_feature_set' are supported because CSFS relies on iterative feature importance estimation for clustering, which benefits from hyperparameter tuning at each iteration or feature set size."
            )
    else:
        for key, value in clustering_config_from_cfg(cfg).items():
            if value is not None:
                raise ValueError(
                    f"clustering.{key} should only be specified when using CSFS as fs_method."
                )

    if cfg.feature_selection.method == "RF_FI" and cfg.hpo.mode != "on":
        raise ValueError(
            "RF_FI feature importance method only supported with hpo turned on, because it is intended that hyperparameters are tuned for better feature importance estimation"
        )

    # Dataset / model / feature settings
    if cfg.dataset.domain not in Constants.DOMAINS:
        raise ValueError(
            f"Invalid domain: {cfg.dataset.domain}. Must be in {Constants.DOMAINS}."
        )

    if cfg.dataset.asset_id is None:
        raise ValueError("Asset ID must be specified.")

    if cfg.model.name not in Constants.MODELS:
        raise ValueError(
            f"Invalid model: {cfg.model.name}. Must be in {Constants.MODELS}."
        )

    if cfg.dataset.type not in Constants.FEATURE_SET_TYPES:
        raise ValueError(
            f"Invalid feature set type: {cfg.dataset.type}. Must be in {Constants.FEATURE_SET_TYPES}."
        )

    if (
        cfg.feature_selection.n_features is None
        or cfg.feature_selection.n_features <= 0
    ):
        raise ValueError("Number of features to select must be a positive integer.")

    if cfg.random_seed is None:
        raise ValueError("Random seed must be specified.")

    # Evaluation settings
    if cfg.evaluation.cv:
        if cfg.evaluation.bootstrapping:
            raise ValueError(
                "Cannot use both cross-validation and bootstrapping at the same time."
            )
        if cfg.evaluation.n_folds is None:
            raise ValueError(
                "Number of folds must be specified when using cross-validation."
            )

    if cfg.evaluation.bootstrapping:
        if cfg.evaluation.n_bootstrap_samples is None:
            raise ValueError(
                "Number of bootstrap samples must be specified when using bootstrapping."
            )

    # HPO settings
    if cfg.hpo.mode is not None and cfg.hpo.mode != "off":
        if not ((cfg.hpo.max_iter is not None) ^ (cfg.hpo.time_budget is not None)):
            raise ValueError(
                "You must specify either hpo.max_iter or hpo.time_budget, not none and not both."
            )

    if cfg.warm_start.enabled:
        if not (
            (cfg.warm_start.max_iter is not None)
            ^ (cfg.warm_start.time_budget is not None)
        ):
            raise ValueError(
                "You must specify either warm_start.max_iter or warm_start.time_budget, but not both."
            )


def build_automl_settings(cfg: DictConfig, model_name: str) -> tuple[dict, dict]:
    """FLAML settings for the HPO/test fits and for the warm start, from the experiment config."""
    # Create AutoML settings from base settings and model-specific settings
    BASE_AUTOML_SETTINGS = {
        "time_budget": cfg.hpo.time_budget,
        "max_iter": cfg.hpo.max_iter,
        "early_stop": cfg.hpo.early_stop,
        "eval_method": "holdout",
        "split_ratio": 0.2,
        "split_type": "time",
        "metric": "mse",  # CustomFLAMLMetrics.median_absolute_error,
        "task": "regression",
        "verbose": 2,
        "n_jobs": cfg.n_jobs,
        "train_time_limit": cfg.hpo.train_time_limit,
        "retrain_full": cfg.hpo.mode == "per_feature_set",
    }

    automl_settings = {
        **BASE_AUTOML_SETTINGS,
        **{
            "estimator_list": [model_name],
        },
    }
    custom_params = transform_custom_params(Constants.CUSTOM_PARAMS)
    if custom_params.get(model_name, None) is not None:
        automl_settings["custom_hp"] = {
            model_name: custom_params[model_name],
        }
    automl_ws_settings = automl_settings.copy()
    automl_ws_settings.update(
        {
            "time_budget": cfg.warm_start.time_budget,
            "max_iter": cfg.warm_start.max_iter,
            "early_stop": cfg.warm_start.early_stop,
            "retrain_full": False,  # Not needed for warmup
        }
    )

    return automl_settings, automl_ws_settings


@dataclass
class ExperimentData:
    """Train+val / test split of one renewables experiment (after the availability filter)."""

    X_train_val: pd.DataFrame
    y_train_val: pd.DataFrame
    datetimes_train_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.DataFrame
    datetimes_test: pd.Series
    # Positions into the (max_datetime-truncated, unfiltered) timeline of the rows used.
    train_val_idx: np.ndarray
    test_idx: np.ndarray
    # Turbine availability of each used test row (all True after availability_filter='drop').
    test_available: np.ndarray
    availability_filter: str
    n_dropped_train_val: int
    n_dropped_test: int


def get_feature_set_columns(
    feature_tags: dict, feature_set_type: str, model_name: str
) -> list[str]:
    """
    Feature columns of a feature set type (in tag-dict order; absent columns are dropped later).

    `forecast_available` and `digital_twin` define a scenario. `literature_<level>_<fa|dt>` is the
    `lit_<level>_<fa|dt>`-tagged subset of that scenario (issue 02).
    """
    literature_tag = None
    scenario = feature_set_type
    if feature_set_type.startswith("literature_"):
        level, short = feature_set_type.removeprefix("literature_").rsplit("_", 1)
        literature_tag = f"lit_{level}_{short}"
        scenario = {"fa": "forecast_available", "dt": "digital_twin"}[short]

    if scenario == "forecast_available":
        inclusion_tags = {"forecast_available"}
        exclusion_tags = {"meta", "target", "power_proxy", "system_state"}
    else:
        inclusion_tags = {"forecast_available", "system_state"}
        exclusion_tags = {"meta", "target", "power_proxy"}

    # Handle cyclical encoding requirement
    if needs_cyclical_encoding(model_name):
        inclusion_tags.add("cyclical_encoding")
        exclusion_tags.add("circular")
    else:
        inclusion_tags.add("circular")
        exclusion_tags.add("cyclical_encoding")

    return get_features_by_tags(
        feature_tags,
        tags_include_all={literature_tag} if literature_tag else None,
        tags_include_any=inclusion_tags,
        tags_exclude=exclusion_tags,
    )


def prepare_experiment_data(cfg: DictConfig, dataset, model_name: str) -> ExperimentData:
    """
    Load the dataset, keep the feature columns of the configured feature set type, split it
    temporally into train+val / test, and apply the availability filter.

    The availability mask is computed on the full dataframe (the forecast_available type drops
    the turbine-state columns it is based on), and the split is computed on the unfiltered
    timeline: filtering happens inside each split, so the test window is identical across
    feature set types and across filtered / unfiltered runs.
    """
    availability_filter = cfg.dataset.get("availability_filter", "none") or "none"
    if availability_filter not in ("none", "drop"):
        raise ValueError(
            f"Invalid dataset.availability_filter: {availability_filter}. Must be 'none' or 'drop'."
        )

    dataset_df = dataset.get_dataframe()
    feature_tags = dataset.get_feature_tags()
    _available = dataset.get_availability_mask(dataset_df).to_numpy(dtype=bool)

    _datetimes = dataset_df["Timestamp"]

    features = get_feature_set_columns(feature_tags, cfg.dataset.type, model_name)

    _X = DataFrameProcessor.filter_columns(features)(dataset_df)
    logging.debug(
        f"X: Removed following meta, target, ... columns: {dataset_df.columns.difference(_X.columns)}"
    )
    _y = DataFrameProcessor.filter_columns(
        get_features_by_tags(
            feature_tags,
            tags_include_any={"target"},
        )
    )(dataset_df)

    logging.debug("Dataset loaded with shape X: {}, y: {}".format(_X.shape, _y.shape))
    logging.debug("Features used: {}".format(_X.columns.tolist()))
    logging.debug("Target used: {}".format(_y.columns.tolist()))

    # Optional timeline truncation (rolling-origin window stress tests): drop everything
    # after max_datetime so the existing tail-based test_ratio split lands on an earlier,
    # different-season block instead of the dataset's true final block.
    max_datetime = cfg.get("max_datetime", None)
    if max_datetime is not None:
        cutoff = pd.Timestamp(max_datetime)
        keep_mask = _datetimes <= cutoff
        logging.debug(
            f"Truncating timeline to max_datetime={cutoff}: "
            f"{keep_mask.sum()}/{len(keep_mask)} rows kept."
        )
        _datetimes = _datetimes[keep_mask].reset_index(drop=True)
        _X = _X[keep_mask].reset_index(drop=True)
        _y = _y[keep_mask].reset_index(drop=True)
        _available = _available[keep_mask.to_numpy()]

    split_indices = DataUtils.get_time_split_indices(
        _datetimes,
        split_ratio=(1 - cfg["test_ratio"], cfg["test_ratio"]),
        gap=pd.to_timedelta(cfg["gap"]),
    )

    for split_idx, split_typ in zip(split_indices, ["Train+Validation", "Test"]):
        logging.debug(f"{split_typ}: index=[{split_idx[0]}, {split_idx[-1]}]")
        logging.debug(
            f"{split_typ}: Datetime=[{_datetimes.iloc[split_idx[0]]}, {_datetimes.iloc[split_idx[-1]]}]"
        )

    train_val_idx = split_indices[0]
    test_idx = split_indices[1]

    n_dropped_train_val = n_dropped_test = 0
    if availability_filter == "drop":
        n_dropped_train_val = int((~_available[train_val_idx]).sum())
        n_dropped_test = int((~_available[test_idx]).sum())
        train_val_idx = train_val_idx[_available[train_val_idx]]
        test_idx = test_idx[_available[test_idx]]
        logging.debug(
            f"Availability filter: dropped {n_dropped_train_val} train+val and "
            f"{n_dropped_test} test rows (turbine stopped in operating wind)."
        )

    return ExperimentData(
        X_train_val=_X.iloc[train_val_idx],
        y_train_val=_y.iloc[train_val_idx],
        datetimes_train_val=_datetimes.iloc[train_val_idx],
        X_test=_X.iloc[test_idx],
        y_test=_y.iloc[test_idx],
        datetimes_test=_datetimes.iloc[test_idx],
        train_val_idx=train_val_idx,
        test_idx=test_idx,
        test_available=_available[test_idx],
        availability_filter=availability_filter,
        n_dropped_train_val=n_dropped_train_val,
        n_dropped_test=n_dropped_test,
    )


def _run_frontier_experiment(
    cfg: DictConfig,
    fslogger: FSLogger,
    *,
    X_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    datetimes_train_val: pd.Series,
    model_name: str,
    automl_settings: dict,
    non_inferiority_config,
) -> None:
    """
    RE8 orchestration: run the standalone backward-elimination frontier over one asset and
    persist the per-K trajectory (val curve + held-out test curve + timings + surviving
    feature sets). One launcher job = one (asset, type, seed) = the whole curve.
    """
    n_val_folds = 1
    if non_inferiority_config is not None:
        n_val_folds = int(non_inferiority_config.get("n_val_folds", 1) or 1)

    logging.debug(
        f"Starting frontier sweep: N={X_train_val.shape[1]} features -> floor "
        f"{cfg.feature_selection.n_features}, R={cfg.feature_selection.n_repeats} repeats, "
        f"{n_val_folds} val fold(s)."
    )
    sweep_start = time.perf_counter()
    trajectory = run_frontier_sweep(
        X_train_val=X_train_val.copy(),
        y_train_val=y_train_val,
        X_test=X_test.copy(),
        y_test=y_test,
        datetimes_train_val=datetimes_train_val,
        model_name=model_name,
        automl_settings=automl_settings,
        metrics=Constants.METRICS,
        scoring="neg_rmse",
        aggregation_mode="median",
        n_val_folds=n_val_folds,
        val_ratio=cfg.feature_selection.val_ratio,
        gap=pd.to_timedelta(cfg.gap),
        n_repeats=cfg.feature_selection.n_repeats,
        floor=cfg.feature_selection.n_features,
        n_bootstrap=cfg.evaluation.n_bootstrap_samples,
        candidate_workers=cfg.feature_selection.get("candidate_workers", 1),
        hpo_workers=cfg.feature_selection.get("hpo_workers", 1),
        random_seed=cfg.random_seed,
    )
    sweep_runtime = time.perf_counter() - sweep_start
    logging.debug(
        f"Frontier sweep finished in {str(datetime.timedelta(seconds=sweep_runtime))}."
    )

    # Persist: a flat CSV for analysis (list columns json-encoded) + the raw object.
    csv_path = fslogger.log_dir / "frontier_trajectory.csv"
    trajectory.to_csv(csv_path, index=False)
    fslogger.save_object("frontier_trajectory", trajectory)
    fslogger.log_metrics({"fs_runtime": sweep_runtime})
    fslogger.save_object("exp_args", cfg)
    fslogger.save()
    fslogger.finalize("success")


def run_experiment(cfg: DictConfig):
    """
    Run a single experiment.

    Args:
        cfg: Nested Hydra configuration
    """
    validate_experiment_args(cfg)

    if cfg.get("dry_run", False):
        logging.debug(
            "Dry run mode enabled. Validating experiment arguments and exiting without execution."
        )
        sys.exit(0)

    seed_everything(cfg["random_seed"])
    model_name = cfg.model.name

    # Built here rather than at the point of use: the spec validates the whole
    # feature-selection configuration, so an invalid one still fails before any
    # dataset is loaded. n_val_folds='auto' stays unresolved until the training
    # history is known (below).
    fs_spec = FeatureSelectionSpec.from_hydra(cfg, model_name)

    fslogger = FSLogger(cfg["name"])
    run_test_only = False

    if len(os.listdir(fslogger.log_dir)) > 0:
        if cfg["name"] == "debug" or cfg["overwrite"]:
            logging.warning(
                f"Experiment with name {cfg['name']} already exists in {fslogger.log_dir}. Overwriting."
            )
            shutil.rmtree(fslogger.log_dir)
            fslogger.log_dir.mkdir(parents=True, exist_ok=True)
        elif not fslogger.has_key("testing"):
            logging.warning(
                f"Experiment with name {cfg['name']} already exists in {fslogger.log_dir}, but no testing metrics found. Running test fit and evaluation on existing experiment results."
            )
            run_test_only = True
        elif cfg.feature_selection.resume_at_iteration is not None:
            logging.debug(
                f"Resuming experiment {cfg['name']} at iteration {cfg.feature_selection.resume_at_iteration}."
            )
        else:
            raise ValueError(
                f"Experiment with name {cfg['name']} already exists in {fslogger.log_dir}."
            )

    # Which code produced this run (issue 04). Kept from the first launch on resume /
    # test-only re-entry, so it names the commit that ran the feature selection.
    version_file = fslogger.log_dir / "code_version.json"
    if not version_file.exists():
        version_file.write_text(json.dumps(code_version()))

    # Add file handler for console logs
    log_filename = (
        fslogger.log_dir
        / f"console_{datetime.datetime.now().strftime('%y-%m-%d_%H-%M')}.log"
    )
    log_filename.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_filename, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    dataset = get_dataset(config=cfg.dataset)
    data = prepare_experiment_data(cfg, dataset, model_name)
    X_train_val, y_train_val = data.X_train_val, data.y_train_val
    X_test, y_test = data.X_test, data.y_test
    datetimes_train_val = data.datetimes_train_val
    train_val_idx, test_idx = data.train_val_idx, data.test_idx

    # Make sure no data leakage occurs
    # data_leakage_value = data_leakage(
    #     test_data=datetimes_test.to_frame("Timestamp"),
    #     train_data=datetimes_train_val.to_frame("Timestamp"),
    #     datetime_col="Timestamp",
    #     group_col=None,
    # )
    # if data_leakage_value != 0:
    #     raise ValueError(f"Data leakage detected. Data leakage value: {data_leakage_value}")

    if cfg.evaluation.bootstrapping:
        test_bootstrap_indices = np.random.randint(
            low=0,
            high=len(test_idx),
            size=(cfg.evaluation.n_bootstrap_samples, len(test_idx)),
        )
    else:
        test_bootstrap_indices = None

    # Available-only test metrics (issue 14). Own generator, so the global RNG stream (and
    # with it every run without this option) is untouched; seeded only by the random seed and
    # the number of available test rows, so a filtered and an unfiltered run of the same
    # asset/seed bootstrap the identical available rows identically.
    available_subset_metrics = cfg.evaluation.get("available_subset_metrics", False)
    test_available_bootstrap_indices = None
    if available_subset_metrics and cfg.evaluation.bootstrapping:
        n_available_test = int(data.test_available.sum())
        test_available_bootstrap_indices = np.random.default_rng(cfg.random_seed).integers(
            0, n_available_test, size=(cfg.evaluation.n_bootstrap_samples, n_available_test)
        )

    if data.availability_filter == "drop":
        fslogger.log_metrics(
            {
                "availability/dropped_train_val": data.n_dropped_train_val,
                "availability/dropped_test": data.n_dropped_test,
            }
        )

    automl_logdir = (
        fslogger.log_dir / "automl" if fslogger.log_dir is not None else None
    )
    automl_logdir.mkdir(parents=True, exist_ok=True)

    automl_settings, automl_ws_settings = build_automl_settings(cfg, model_name)

    non_inferiority_config = resolve_auto_n_val_folds(
        cfg.feature_selection.get("non_inferiority", None), datetimes_train_val
    )

    # RE8 frontier sweep: replaces the single-budget FS + test-fit stages with one warm
    # backward-elimination descent that records every K (see exp_configs/RE8_FRONTIER_PLAN.md).
    if cfg.feature_selection.get("sweep", None) == "full":
        _run_frontier_experiment(
            cfg,
            fslogger,
            X_train_val=X_train_val,
            y_train_val=y_train_val.values.ravel(),
            X_test=X_test,
            y_test=y_test.values.ravel(),
            datetimes_train_val=datetimes_train_val,
            model_name=model_name,
            automl_settings=automl_settings,
            non_inferiority_config=non_inferiority_config,
        )
        return

    # Configuration for FS method: the declarative half was validated at the top
    # of this function; only the runtime half depends on the loaded data.
    fs_spec = fs_spec.model_copy(
        update={
            "non_inferiority": NonInferioritySpec(
                **(OmegaConf.to_container(non_inferiority_config, resolve=True)
                   if isinstance(non_inferiority_config, DictConfig)
                   else dict(non_inferiority_config or {}))
            )
        }
    )
    fs_context = FSRunContext(
        datetimes=datetimes_train_val,
        metrics=Constants.METRICS,
        task=dataset.get_task(),
        automl_settings=automl_settings,
        automl_ws_settings=automl_ws_settings,
        automl_log_dir=automl_logdir,
    )

    if not run_test_only:
        feature_selector = build_selector(fs_spec, fs_context, logger=fslogger)
        logging.debug("Start feature selection process.")
        fs_start_time = time.perf_counter()
        feature_selector.fit(
            X=X_train_val.copy(),
            y=y_train_val.copy().values.ravel(),
        )
        fs_end_time = time.perf_counter()
        fs_runtime = fs_end_time - fs_start_time
        logging.debug(
            f"Feature selection finished in {str(datetime.timedelta(seconds=fs_runtime))}. Selected features: {feature_selector.get_feature_names_out()}"
        )

        fslogger.log_metrics({"fs_runtime": fs_runtime})

        # fslogger.save_object("csfs", feature_selector)
        fslogger.save_object(
            "feature_names_out", feature_selector.get_feature_names_out()
        )

    feature_names_out = fslogger.fetch_object("feature_names_out")
    if feature_names_out is None:
        raise ValueError(
            "Selected feature names not found in logger. Cannot proceed with test fitting and evaluation. Make sure that feature names are logged with key 'feature_names_out' at the end of the feature selection process."
        )

    logging.debug("Start fitting on test set.")
    logging.debug(
        f"Seed_everything with seed {cfg.random_seed} before fitting on test set."
    )
    seed_everything(cfg.random_seed)

    test_fit_kwargs = automl_settings.copy()
    test_fit_kwargs["retrain_full"] = True

    logging.debug("Start warmup for test fit")
    warmup_est = get_automl_with_registered_models(models_to_register=[model_name])
    warmup_est.fit(
        X_train_val.copy().loc[:, feature_names_out],
        y_train_val.copy().values.ravel(),
        **automl_settings,
    )
    logging.debug("Finished warmup.")
    test_fit_kwargs["starting_points"] = warmup_est.best_config_per_estimator

    # fit multiple times to account for variability in fitting process
    for i in range(cfg.evaluation.n_test_fits):
        est = get_automl_with_registered_models(models_to_register=[model_name])
        test_fit_start_time = time.perf_counter()
        est.fit(
            X_train_val.copy().loc[:, feature_names_out],
            y_train_val.copy().values.ravel(),
            **test_fit_kwargs,
            log_file_name=automl_logdir / "testing"
            if automl_logdir is not None
            else None,
        )
        test_fit_end_time = time.perf_counter()
        test_fit_duration = test_fit_end_time - test_fit_start_time
        logging.debug(
            f"Test fit finished in {str(datetime.timedelta(seconds=test_fit_duration))}."
        )
        test_results = dict()
        test_results["duration"] = test_fit_duration
        test_results["n_trials"] = est._search_states[model_name].total_iter
        fslogger.log_metrics(flatten_dict(test_results, parent_key="testing"))

        testing_metrics, test_predictions = evaluate_on_test_set(
            est,
            X_test=X_test.copy().loc[:, feature_names_out],
            y_test=y_test.copy().values.ravel(),
            scoring=Constants.METRICS,
            bootstrap_sample_size=cfg.evaluation.n_bootstrap_samples,
            test_set_bootstrap=cfg.evaluation.bootstrapping,
            bootstrap_indices=test_bootstrap_indices,
            return_predictions=True,
        )

        fslogger.log_metrics_array(flatten_dict(testing_metrics, parent_key="testing"))
        # Per-row predictions (n_test_fits x n_test, aligned with test_idx) for post-hoc
        # subset analyses without re-running.
        fslogger.log_metrics_array(
            {"testing/predictions": test_predictions.astype(np.float32).reshape(1, -1)}
        )

        if available_subset_metrics:
            available_metrics = score_predictions(
                y_test.values.ravel()[data.test_available],
                test_predictions[data.test_available],
                scoring=Constants.METRICS,
                bootstrap_indices=test_available_bootstrap_indices,
            )
            fslogger.log_metrics_array(
                flatten_dict(available_metrics, parent_key="testing_available")
            )

    split_arrays = {
        "train_val_idx": train_val_idx,
        "test_idx": test_idx,
        "test_bootstrap_indices": test_bootstrap_indices,
    }
    if available_subset_metrics:
        split_arrays["test_available_mask"] = data.test_available
        split_arrays["test_available_bootstrap_indices"] = test_available_bootstrap_indices
    fslogger.log_metrics_array(split_arrays)
    fslogger.save_object("exp_args", cfg)
    fslogger.save()
    fslogger.finalize("success")
