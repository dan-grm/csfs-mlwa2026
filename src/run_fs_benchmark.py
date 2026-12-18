"""
Run a feature selection method on a benchmark dataset and report selection quality,
downstream predictive performance, and runtime.

This is the fast iteration loop for method development: benchmarks have known
ground-truth relevant features (and redundancy clusters), so changes to CSFS (e.g.,
the non-inferiority test) can be evaluated directly, without the full renewable
energy pipeline.

Examples
--------
    python src/run_fs_benchmark.py --benchmark correlated_clusters --fs-method CSFS \
        --model lgbm --n-features 4 --clustering-method hierarchical \
        --clustering-distance pearson --clustering-linkage average --clustering-group-size 3 \
        --ni-test t_test --ni-margin 0.02 --ni-margin-mode relative

    python src/run_fs_benchmark.py --benchmark friedman1 --fs-method f_value --n-features 5
"""

import argparse
import datetime
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightning import seed_everything

from config.constants import Constants
from config.provenance import code_version
from data.benchmarks import BENCHMARK_REGISTRY, get_benchmark, selection_scores
from data.data_processing import DataUtils
from feature_selection.feature_selection import build_selector
from feature_selection.spec import FeatureSelectionSpec, FSRunContext
from models.models import get_sklearn_estim
from training.logging import FSLogger
from utils.eval import CustomScorers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", required=True, choices=sorted(BENCHMARK_REGISTRY)
    )
    parser.add_argument(
        "--fs-method",
        default="CSFS",
        choices=[
            "CSFS",
            "SFS",
            "f_value",
            "mutual_info",
            "mrmr",
            "boruta",
            "powershap",
            "stability",
        ],
    )
    parser.add_argument(
        "--model",
        default="lgbm",
        choices=Constants.MODELS,
        help="Estimator used internally by the FS method (the wrapper model for CSFS/SFS).",
    )
    parser.add_argument(
        "--eval-models",
        default="lgbm",
        help="Comma-separated models used to evaluate the selected feature set downstream "
        "(e.g. 'lgbm,linear' to test cross-model transfer). Each must be in Constants.MODELS.",
    )
    parser.add_argument(
        "--n-features",
        type=float,
        required=True,
        help="Target number of features to select. A value >= 1 is an absolute count; "
        "a value in (0, 1) is a fraction of the available features (floored at 2). "
        "Capped at the number of available features.",
    )
    parser.add_argument("--direction", default="backward", choices=["backward", "forward"])
    parser.add_argument(
        "--collapse-redundant",
        action="store_true",
        help="CSFS only: enable the cluster-collapse tier (test keeping only a "
        "representative of a cluster before falling back to feature-level testing).",
    )
    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="CSFS only: stop as soon as no further removal is non-inferior, letting "
        "CSFS determine its own feature count (n_features acts as a floor). Use with a "
        "small --n-features to read off CSFS's adaptive selection size.",
    )
    # Clustering configuration (CSFS only). All hyperparameters are explicit: each
    # clustering method validates that exactly the parameters it needs are provided
    # (see feature_selection.clustering.validate_clustering_config).
    parser.add_argument(
        "--clustering-method",
        default=None,
        choices=Constants.CLUSTERING_METHODS,
        help="Required for CSFS.",
    )
    parser.add_argument(
        "--clustering-group-size",
        type=int,
        default=None,
        help="Granularity: k = ceil(n_features / group_size) clusters. Required for "
        "random/feature_importance/hierarchical/kmedoids/varclus.",
    )
    parser.add_argument(
        "--clustering-distance",
        default=None,
        choices=Constants.CLUSTERING_DISTANCES,
        help="Feature distance measure. Required for hierarchical/kmedoids/community.",
    )
    parser.add_argument(
        "--clustering-linkage",
        default=None,
        choices=Constants.LINKAGE_METHODS,
        help="Linkage method. Required for hierarchical clustering.",
    )
    parser.add_argument(
        "--clustering-edge-threshold",
        type=float,
        default=None,
        help="Minimum feature similarity for a graph edge. Required for community clustering.",
    )
    parser.add_argument(
        "--clustering-resolution",
        type=float,
        default=None,
        help="Louvain resolution (higher -> more, smaller communities). Required for community clustering.",
    )
    parser.add_argument(
        "--distance-sample-size",
        type=int,
        default=None,
        help="Optional row subsample for the distance estimation (None = all rows).",
    )
    # Non-inferiority test configuration (CSFS only)
    parser.add_argument(
        "--ni-test",
        default="bootstrap_quantile",
        choices=["bootstrap_quantile", "t_test", "wilcoxon"],
    )
    parser.add_argument("--ni-margin", type=float, default=0.0)
    parser.add_argument(
        "--ni-margin-mode", default="absolute", choices=["absolute", "relative"]
    )
    parser.add_argument(
        "--ni-anchor",
        default="moving",
        choices=["moving", "original", "best"],
        help="Reference set for the NI test: 'moving' (previous set; per-step only), "
        "'original' (static full-feature set), or 'best' (high-water-mark anchor; "
        "bounds cumulative drift while banking improvements).",
    )
    parser.add_argument("--ni-alpha", type=float, default=0.05)
    parser.add_argument(
        "--ni-alpha-adjustment", default="none", choices=["none", "bonferroni"]
    )
    parser.add_argument(
        "--ni-n-val-folds",
        type=int,
        default=1,
        help="Environment-robust validation: number of temporally-disjoint validation "
        "windows. 1 = a single temporal split. K > 1 = expanding-window folds, where a "
        "candidate must pass the non-inferiority test in EVERY window "
        "(intersection-union). CSFS only; cost scales with K.",
    )
    # Baseline method options (mrmr, boruta, powershap, stability)
    parser.add_argument(
        "--mrmr-relevance", default="mi", choices=["f", "mi"], help="MRMR relevance measure."
    )
    parser.add_argument(
        "--stability-base", default="lasso", choices=["lasso", "rf"], help="Stability selection base method."
    )
    parser.add_argument(
        "--powershap-iterations", type=int, default=10, help="PowerSHAP power iterations."
    )
    # Data/evaluation configuration
    parser.add_argument(
        "--scoring",
        default=None,
        help="Primary metric key for the wrapper methods. Default: 'neg_rmse' (regression) / 'accuracy' (classification). "
        "Must be a key of Constants.METRICS resp. Constants.CLF_METRICS.",
    )
    parser.add_argument("--n-samples", type=int, default=None, help="Override benchmark size (synthetic benchmarks only).")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Cap the benchmark at the first N rows after loading (real datasets are "
        "already row-shuffled). Keeps the wrapper methods tractable on the large "
        "datasets; the same cap applies to every method for a fair comparison.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Data directory for benchmarks requiring a manual download (microsoft/MSLR-WEB10K).",
    )
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.333333)
    parser.add_argument("--gap", default="1D")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default=None, help="Experiment/log name. Default: auto-generated.")
    parser.add_argument("--output", default=None, help="Path for the JSON results file. Default: <log_dir>/benchmark_results.json")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def get_selected_feature_names(selector, feature_names: list[str]) -> list[str]:
    """
    Extract selected feature names from any of the supported selector types
    (CSFS returns names directly; sklearn selectors return boolean masks).
    """
    support = selector.get_support()
    if len(support) > 0 and isinstance(support[0], (bool, np.bool_)):
        return [f for f, keep in zip(feature_names, support) if keep]
    return [f for f in support if f in feature_names]


def evaluate_downstream(
    model_name: str,
    task: str,
    metrics: dict,
    features: list[str],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, float]:
    """
    Train the model with default hyperparameters on the given features and return all
    positive-sign test metrics of the task (e.g. rmse/mae/r2 for regression,
    accuracy/macro_f1 for classification).
    """
    est = get_sklearn_estim(model_name, task=task, best_flaml_config=None)
    est.fit(X_train.loc[:, features], y_train)
    y_pred = np.asarray(est.predict(X_test.loc[:, features]))
    return {
        key: float(CustomScorers.get_scorer(func_name, sign)(y_test, y_pred, None))
        for key, (func_name, sign) in metrics.items()
        if sign == "+"
    }


def main() -> dict:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    seed_everything(args.seed)

    # Fail fast on an invalid feature-selection configuration, before any data
    # loading. n_features and scoring are resolved against the benchmark below.
    fs_spec = FeatureSelectionSpec.from_cli(args)

    eval_models = [m.strip() for m in args.eval_models.split(",") if m.strip()]
    unknown_models = [m for m in eval_models if m not in Constants.MODELS]
    if unknown_models:
        raise ValueError(
            f"--eval-models contains unknown model(s) {unknown_models}. "
            f"Available: {Constants.MODELS}"
        )

    benchmark_kwargs = {"random_seed": args.seed}
    if args.benchmark.startswith("correlated_clusters") or args.benchmark in [
        "friedman1",
        "linear_redundant",
    ]:
        if args.n_samples is not None:
            benchmark_kwargs["n_samples"] = args.n_samples
    if args.benchmark == "microsoft" and args.data_dir is not None:
        benchmark_kwargs["data_dir"] = args.data_dir
    benchmark = get_benchmark(args.benchmark, **benchmark_kwargs)

    n_rows_full = len(benchmark.X)
    if args.max_rows is not None and n_rows_full > args.max_rows:
        # Real datasets are already row-shuffled; synthetic ones are i.i.d., so the first
        # N rows are an unbiased subsample. Same cap for every method -> fair comparison.
        benchmark.X = benchmark.X.iloc[: args.max_rows].reset_index(drop=True)
        benchmark.y = benchmark.y.iloc[: args.max_rows].reset_index(drop=True)
        benchmark.datetimes = benchmark.datetimes.iloc[: args.max_rows].reset_index(drop=True)
        logging.info(f"Capped {benchmark.name} from {n_rows_full} to {len(benchmark.X)} rows.")

    # Resolve the feature budget: absolute (>=1) or a fraction of the available features.
    n_avail = len(benchmark.feature_names)
    if 0 < args.n_features < 1:
        n_features = max(2, round(args.n_features * n_avail))
    else:
        n_features = int(round(args.n_features))
    n_features = min(n_features, n_avail)

    task = benchmark.task
    metrics = Constants.METRICS if task == "regression" else Constants.CLF_METRICS
    scoring = args.scoring or ("neg_rmse" if task == "regression" else "accuracy")
    if scoring not in metrics:
        raise ValueError(
            f"scoring '{scoring}' is not available for task '{task}'. "
            f"Available: {sorted(metrics)}"
        )
    if task == "classification" and args.fs_method in ["mrmr", "boruta", "powershap", "stability"]:
        logging.warning(
            f"fs_method '{args.fs_method}' uses regression estimators/relevance measures "
            "internally and is not adapted to classification targets yet; results on "
            "classification benchmarks should be interpreted with care."
        )

    name = args.name or (
        f"fs_benchmark/{benchmark.name}/{args.fs_method}_{args.model}_seed{args.seed}_"
        + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    fslogger = FSLogger(name=name)

    # Temporal train+val/test split (consistent with the main pipeline)
    gap = pd.to_timedelta(args.gap)
    split_indices = DataUtils.get_time_split_indices(
        benchmark.datetimes,
        split_ratio=(1 - args.test_ratio, args.test_ratio),
        gap=gap,
    )
    train_val_idx, test_idx = split_indices
    X_train_val = benchmark.X.iloc[train_val_idx]
    y_train_val = benchmark.y.iloc[train_val_idx].values.ravel()
    X_test = benchmark.X.iloc[test_idx]
    y_test = benchmark.y.iloc[test_idx].values.ravel()
    datetimes_train_val = benchmark.datetimes.iloc[train_val_idx]

    fs_spec = fs_spec.model_copy(
        update={"n_features_to_select": n_features, "scoring": scoring}
    )
    fs_context = FSRunContext(
        datetimes=datetimes_train_val,
        metrics=metrics,
        task=task,
        automl_settings=None,
        automl_ws_settings=None,
        automl_log_dir=None,
    )

    selector = build_selector(fs_spec, fs_context, logger=fslogger)
    t0 = time.perf_counter()
    selector.fit(X_train_val.copy(), y_train_val.copy())
    fs_runtime = time.perf_counter() - t0
    selected = get_selected_feature_names(selector, benchmark.feature_names)
    logging.info(
        f"{args.fs_method} selected {len(selected)} features in {fs_runtime:.1f} s: {selected}"
    )

    results = {
        "benchmark": benchmark.name,
        "task": task,
        "fs_method": args.fs_method,
        "model": args.model,
        "n_features": n_features,
        "n_features_requested": args.n_features,
        "scoring": scoring,
        "collapse_redundant": args.collapse_redundant,
        "eval_models": eval_models,
        "n_rows": len(benchmark.X),
        "n_rows_full": n_rows_full,
        "seed": args.seed,
        **code_version(),
        "non_inferiority": {
            "test": fs_spec.non_inferiority.test,
            "margin": fs_spec.non_inferiority.margin,
            "margin_mode": fs_spec.non_inferiority.margin_mode,
            "anchor": fs_spec.non_inferiority.anchor,
            "alpha": fs_spec.non_inferiority.alpha,
            "alpha_adjustment": fs_spec.non_inferiority.alpha_adjustment,
            "n_val_folds": fs_spec.non_inferiority.n_val_folds,
        },
        "clustering": {
            "clustering_method": args.clustering_method,
            "group_size": args.clustering_group_size,
            "distance": args.clustering_distance,
            "linkage_method": args.clustering_linkage,
            "edge_threshold": args.clustering_edge_threshold,
            "resolution": args.clustering_resolution,
            "distance_sample_size": args.distance_sample_size,
        },
        "selected_features": selected,
        "fs_runtime_s": fs_runtime,
    }

    if benchmark.relevant_features is not None:
        results["selection_quality"] = selection_scores(
            selected_features=selected,
            relevant_features=benchmark.relevant_features,
            all_features=benchmark.feature_names,
            redundancy_groups=benchmark.redundancy_groups,
            signal_loadings=benchmark.signal_loadings,
        )
        logging.info(f"Selection quality: {results['selection_quality']}")

    # Evaluate the selected set (and the all-features baseline) with each eval model, so
    # that we can check whether the selection transfers across model families.
    results["test_scores_selected"] = {}
    results["test_scores_all_features"] = {}
    for eval_model in eval_models:
        results["test_scores_selected"][eval_model] = evaluate_downstream(
            eval_model, task, metrics, selected, X_train_val, y_train_val, X_test, y_test
        )
        results["test_scores_all_features"][eval_model] = evaluate_downstream(
            eval_model, task, metrics, benchmark.feature_names, X_train_val, y_train_val, X_test, y_test
        )
        logging.info(
            f"[{eval_model}] selected: {results['test_scores_selected'][eval_model]} "
            f"(all features: {results['test_scores_all_features'][eval_model]})"
        )

    fslogger.finalize("finished")
    output = Path(args.output) if args.output else fslogger.log_dir / "benchmark_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    logging.info(f"Results written to {output}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
