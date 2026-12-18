#!/usr/bin/env python3
"""
Downtime evidence for the wind availability filter (issue 14, decision D7).

Per turbine, with the renewables pipeline's own split (test_ratio, gap, max_datetime), the
feature-selection validation split (val_ratio) and its FLAML model settings:
  - stopped share: rows where the turbine is stopped in operating wind, in train+val and test;
  - all-features test fit on the unfiltered data: RMSE on all test rows vs on the available ones,
    and the share of the test SSE caused by stopped rows; RMSE of the same fit on filtered data;
  - calendar check: fit on the FS training part with / without the calendar features
    (DayOfYear, MinuteOfDay incl. encodings), scored on the FS validation window and on the
    test window, unfiltered vs filtered. Positive = calendar features help.

Usage:
    uv run ./src/analyze_downtime.py                         # T01 T06 T07 T11, forecast_available
    uv run ./src/analyze_downtime.py --types forecast_available digital_twin --seeds 42 43 44
Output: $REPORT_DIR/renewables/downtime.csv (one row per asset x type x seed).
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config.constants import Paths  # noqa: E402
from data import get_dataset  # noqa: E402
from data.data_processing import DataUtils  # noqa: E402
from models.models import get_automl_with_registered_models  # noqa: E402
from pytorch_lightning import seed_everything  # noqa: E402
from run_single_experiment import (  # noqa: E402
    build_automl_settings,
    prepare_experiment_data,
)

logger = logging.getLogger(__name__)

CALENDAR_PREFIXES = ("DayOfYear", "MinuteOfDay")


def _config(asset: str, fs_type: str, model: str, seed: int, max_iter: int | None, n_jobs: int):
    cfg = OmegaConf.load(Paths.EXP_CONFIG_PATH / "base.yaml")
    overrides = {
        "name": "analyze_downtime",
        "random_seed": seed,
        "n_jobs": n_jobs,
        "dataset": {"domain": "wind", "asset_id": asset, "type": fs_type},
        "model": {"name": model},
        # One test-style HPO per fit (retrain_full), as for the pipeline's test fits.
        "hpo": {"mode": "per_feature_set"},
    }
    if max_iter is not None:
        overrides["hpo"]["max_iter"] = max_iter
    return OmegaConf.merge(cfg, overrides)


def _fit_predict(cfg, X_fit, y_fit, X_eval_list):
    automl_settings, _ = build_automl_settings(cfg, cfg.model.name)
    automl_settings = {**automl_settings, "retrain_full": True, "verbose": 0}
    seed_everything(cfg.random_seed)
    est = get_automl_with_registered_models(models_to_register=[cfg.model.name])
    est.fit(X_fit, np.asarray(y_fit).ravel(), **automl_settings)
    return [np.asarray(est.predict(X)) for X in X_eval_list]


def _rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y).ravel() - pred) ** 2)))


def _calendar_effect(cfg, data) -> dict:
    """Relative RMSE change from removing the calendar features (positive = they help)."""
    fit_idx, val_idx = DataUtils.get_time_split_indices(
        data.datetimes_train_val.reset_index(drop=True),
        gap=pd.to_timedelta(cfg.gap),
        split_ratio=(1 - cfg.feature_selection.val_ratio, cfg.feature_selection.val_ratio),
    )
    X_tv, y_tv = data.X_train_val, data.y_train_val
    cols_cal = list(X_tv.columns)
    cols_nocal = [c for c in cols_cal if not c.startswith(CALENDAR_PREFIXES)]
    rmse = {}
    for name, cols in [("cal", cols_cal), ("nocal", cols_nocal)]:
        pred_val, pred_test = _fit_predict(
            cfg,
            X_tv.iloc[fit_idx][cols],
            y_tv.iloc[fit_idx],
            [X_tv.iloc[val_idx][cols], data.X_test[cols]],
        )
        rmse[name] = (_rmse(y_tv.iloc[val_idx], pred_val), _rmse(data.y_test, pred_test))
    return {
        "calendar_gain_val": (rmse["nocal"][0] - rmse["cal"][0]) / rmse["cal"][0],
        "calendar_gain_test": (rmse["nocal"][1] - rmse["cal"][1]) / rmse["cal"][1],
    }


def analyze(asset: str, fs_type: str, model: str, seed: int, max_iter, n_jobs) -> dict:
    row = {"asset": asset, "fs_type": fs_type, "model": model, "seed": seed}
    datasets = {}
    for availability_filter in ["none", "drop"]:
        cfg = _config(asset, fs_type, model, seed, max_iter, n_jobs)
        OmegaConf.update(cfg, "dataset.availability_filter", availability_filter)
        datasets[availability_filter] = (cfg, prepare_experiment_data(cfg, get_dataset(cfg.dataset), model))
    cfg_none, unfiltered = datasets["none"]
    cfg_drop, filtered = datasets["drop"]

    row["stopped_share_train_val"] = filtered.n_dropped_train_val / len(unfiltered.train_val_idx)
    row["stopped_share_test"] = filtered.n_dropped_test / len(unfiltered.test_idx)

    (pred,) = _fit_predict(cfg_none, unfiltered.X_train_val, unfiltered.y_train_val, [unfiltered.X_test])
    y_test = unfiltered.y_test.to_numpy().ravel()
    available = unfiltered.test_available
    err2 = (y_test - pred) ** 2
    row["test_rmse_unfiltered_all"] = float(np.sqrt(err2.mean()))
    row["test_rmse_unfiltered_available"] = float(np.sqrt(err2[available].mean()))
    row["stopped_sse_share_test"] = float(err2[~available].sum() / err2.sum())

    (pred,) = _fit_predict(cfg_drop, filtered.X_train_val, filtered.y_train_val, [filtered.X_test])
    row["test_rmse_filtered"] = _rmse(filtered.y_test, pred)

    for label, (cfg, data) in [("unfiltered", datasets["none"]), ("filtered", datasets["drop"])]:
        for key, value in _calendar_effect(cfg, data).items():
            row[f"{key}_{label}"] = value
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", nargs="+", default=["T01", "T06", "T07", "T11"])
    parser.add_argument("--types", nargs="+", default=["forecast_available"],
                        choices=["forecast_available", "digital_twin"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--model", default="lgbm")
    parser.add_argument("--max-iter", type=int, default=None, help="HPO trials (default: base.yaml hpo.max_iter)")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out-dir", default=None, help="Output dir (default: $REPORT_DIR/renewables)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    rows = []
    for asset in args.assets:
        for fs_type in args.types:
            for seed in args.seeds:
                logger.info("Analyzing %s %s seed %d", asset, fs_type, seed)
                rows.append(analyze(asset, fs_type, args.model, seed, args.max_iter, args.n_jobs))

    out_dir = Path(args.out_dir) if args.out_dir else Paths.REPORT / "renewables"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "downtime.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("\n%s", df.round(3).to_string(index=False))
    logger.info("-> %s", out_dir / "downtime.csv")


if __name__ == "__main__":
    main()
