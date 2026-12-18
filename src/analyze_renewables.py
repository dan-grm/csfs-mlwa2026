#!/usr/bin/env python3
"""
Aggregate the renewables campaign (RE1-RE4) FSLogger artifacts into tidy tables.

Usage:
    uv run ./src/analyze_renewables.py collect            # -> report/renewables/runs.csv (+ features.csv)
    uv run ./src/analyze_renewables.py collect --re re1   # restrict to one experiment family
    uv run ./src/analyze_renewables.py ledger             # -> removal_ledger.csv (+ ledger_summary.csv)
    uv run ./src/analyze_renewables.py collect --view paper   # -> report/renewables_paper/ (paper numbers)
    uv run ./src/analyze_renewables.py ledger --view paper

Views: ``archive`` reads every family under $LOGS_DIR/renewables as run (wind forecast_available
unfiltered). ``paper`` is what the paper reports (D7, D8): RE1-RE4 only, with the wind
forecast_available cells taken from the availability-filtered re-runs ($LOGS_DIR/renewables_avail,
issue 15) instead of the archive.

Each run directory under logs/renewables/<re>/<name>/ is one row:
  re, domain, asset, model, fs_type, method, seed, n_selected, fs_runtime,
  rmse_mean/median/std (over the 10 test fits x 100 bootstrap draws),
  mae_median, r2_median, test_fit_duration_mean, status,
  availability_filter (+ availability_dropped_*), and available_<metric>_* from
  testing_available/ when the run logged available-only test metrics.

Selected features go to features.csv in long format (one row per selected feature)
for the selection-frequency / stability analyses.
"""

import argparse
import logging
import pickle
import re as _re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config.constants import Paths  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

NAME_RE = _re.compile(
    r"^(?P<domain>wind|pv)-(?P<asset>[^_]+)_(?P<model>[^_]+)_"
    r"(?P<fs_type>forecast_available|digital_twin|literature_(?:minimal|typical)_(?:fa|dt))"
    r"_(?P<method>.+)_seed-(?P<seed>\d+)"
    r"(?:_window-(?P<window>[A-Za-z0-9]+))?$"
)


def _load_scalar(path: Path):
    if not path.exists():
        return None
    arr = np.load(path, allow_pickle=True)
    return float(np.asarray(arr).ravel()[0])


def _load_array(path: Path):
    if not path.exists():
        return None
    return np.asarray(np.load(path, allow_pickle=True), dtype=float).ravel()


def _availability_filter(run_dir: Path) -> str | None:
    """dataset.availability_filter from exp_args.pkl; runs predating the option are 'none'."""
    args_file = run_dir / "exp_args.pkl"
    if not args_file.exists():
        return None
    with open(args_file, "rb") as f:
        cfg = pickle.load(f)
    return cfg.dataset.get("availability_filter", None) or "none"


def collect(res: str | None = None, root: str = "renewables") -> tuple[pd.DataFrame, pd.DataFrame]:
    """root: subdirectory of $LOGS_DIR to read ("renewables", or "renewables_avail" for issue 15)."""
    base = Paths.LOGS / root
    run_rows, feat_rows = [], []
    re_dirs = sorted(d for d in base.iterdir() if d.is_dir() and (res is None or d.name == res))

    for re_dir in re_dirs:
        for run_dir in sorted(d for d in re_dir.iterdir() if d.is_dir()):
            m = NAME_RE.match(run_dir.name)
            if not m:
                logger.warning("Unparseable run name: %s", run_dir.name)
                continue
            meta = m.groupdict()
            meta["seed"] = int(meta["seed"])
            meta["window"] = meta["window"] or "C"
            row = {"re": re_dir.name, **meta, "run_name": run_dir.name}

            status_file = run_dir / "status.txt"
            row["status"] = status_file.read_text().strip() if status_file.exists() else "missing"

            feats_file = run_dir / "feature_names_out.pkl"
            feats = None
            if feats_file.exists():
                with open(feats_file, "rb") as f:
                    feats = list(pickle.load(f))
            row["n_selected"] = len(feats) if feats is not None else None

            row["fs_runtime"] = _load_scalar(run_dir / "fs_runtime.npy")

            testing = run_dir / "testing"
            for metric in ["rmse", "mae", "r2", "neg_rmse"]:
                arr = _load_array(testing / f"{metric}.npy")
                if arr is None:
                    continue
                row[f"{metric}_mean"] = float(arr.mean())
                row[f"{metric}_median"] = float(np.median(arr))
                row[f"{metric}_std"] = float(arr.std())
            testing_available = run_dir / "testing_available"
            for metric in ["rmse", "mae", "r2"]:
                arr = _load_array(testing_available / f"{metric}.npy")
                if arr is None:
                    continue
                row[f"available_{metric}_mean"] = float(arr.mean())
                row[f"available_{metric}_median"] = float(np.median(arr))
                row[f"available_{metric}_std"] = float(arr.std())
            for key in ["dropped_train_val", "dropped_test"]:
                row[f"availability_{key}"] = _load_scalar(run_dir / "availability" / f"{key}.npy")
            row["availability_filter"] = _availability_filter(run_dir)
            dur = _load_array(testing / "duration.npy")
            row["test_fit_duration_mean"] = float(dur.mean()) if dur is not None else None
            row["complete"] = (testing / "rmse.npy").exists() and feats is not None

            run_rows.append(row)
            if feats is not None:
                for feat in feats:
                    feat_rows.append({**{k: row[k] for k in
                                         ["re", "domain", "asset", "model", "fs_type", "method", "seed", "window"]},
                                      "feature": feat})

    return pd.DataFrame(run_rows), pd.DataFrame(feat_rows)


def accepted_removals(run_dir: Path) -> list[tuple[int, int, list, Path | None]] | None:
    """
    (removal order, cluster id, removed features, NI artifact dir) per accepted CSFS removal,
    or None for runs without CSFS removal artifacts. The dir is None when it is missing.

    `selected_cluster_id.npy` holds the accepted cluster id per iteration (clusters are computed
    once; feature-level removals appear as split-off singleton clusters in final_clusters.pkl,
    their NI artifacts under feature_<name>). Shared by build_ledger and reproduce.py pack.
    """
    sel_file = run_dir / "selected_cluster_id.npy"
    ni_dir = run_dir / "non_inferiority"
    clusters_file = run_dir / "final_clusters.pkl"
    if not clusters_file.exists():
        clusters_file = run_dir / "initial_clusters.pkl"
    if not (sel_file.exists() and ni_dir.exists() and clusters_file.exists()):
        return None
    with open(clusters_file, "rb") as f:
        clusters = pickle.load(f)
    # Collapse tier (collapse_redundant, csfs-fast): the NI test runs on key collapse_<origin>
    # (logged as feature_collapse_<origin>), and the accepted removal is the remainder split
    # off under a new cluster id. Both ids are logged pairwise, once per accepted collapse.
    remainder_to_origin = {}
    if (run_dir / "collapse_remainder_cluster_id.npy").exists():
        rem = np.atleast_1d(np.load(run_dir / "collapse_remainder_cluster_id.npy", allow_pickle=True))
        org = np.atleast_1d(np.load(run_dir / "collapse_origin_cluster_id.npy", allow_pickle=True))
        remainder_to_origin = {int(r): int(o) for r, o in zip(rem, org)}
    out = []
    for order, cid in enumerate(np.asarray(np.load(sel_file, allow_pickle=True)).ravel()):
        cid = int(cid)
        features = clusters.get(cid, [])
        cand_dir = ni_dir / str(order) / str(cid)
        if not cand_dir.exists() and len(features) == 1:
            cand_dir = ni_dir / str(order) / f"feature_{features[0]}"
        if not cand_dir.exists() and cid in remainder_to_origin:
            cand_dir = ni_dir / str(order) / f"feature_collapse_{remainder_to_origin[cid]}"
        out.append((order, cid, features, cand_dir if cand_dir.exists() else None))
    return out


def build_ledger(res: str | None = None, root: str = "renewables") -> pd.DataFrame:
    """
    Removal ledger: one row per accepted CSFS removal, with the certified worst-case cost.

    For each removal the NI test guarantees (at confidence 1 - alpha) that the validation
    score change is at least `lower_bound`; with K > 1 folds the binding certificate is the
    worst fold. Expressed relative to the baseline RMSE of that iteration:
        max_cost_rel = -worst_lower_bound / baseline_rmse
    reads as "removing these features costs at most max_cost_rel of the baseline RMSE, in
    every validation environment, at 95% confidence" (negative = certified improvement).

    Reconstruction: see accepted_removals().
    """
    base = Paths.LOGS / root  # root: subdirectory of $LOGS_DIR, as in collect()
    rows = []
    re_dirs = sorted(d for d in base.iterdir() if d.is_dir() and (res is None or d.name == res))

    for re_dir in re_dirs:
        for run_dir in sorted(d for d in re_dir.iterdir() if d.is_dir()):
            m = NAME_RE.match(run_dir.name)
            if not m:
                continue
            meta = m.groupdict()
            meta["seed"] = int(meta["seed"])
            meta["window"] = meta["window"] or "C"

            accepted = accepted_removals(run_dir)
            if accepted is None:
                continue  # non-CSFS run or no accepted removals

            for order, cid, features, cand_dir in accepted:
                if cand_dir is None:
                    logger.warning("No NI artifacts for removal %d (cluster %d) in %s",
                                   order, cid, run_dir.name)
                    continue

                lb = _load_scalar(cand_dir / "lower_bound.npy")
                fold_lbs = [(f.name, _load_scalar(f / "lower_bound.npy"))
                            for f in sorted(cand_dir.glob("fold_*"))]

                # Baseline scores are pooled as n_folds consecutive blocks of equal length
                # (one per fold) - slice to get each fold's own baseline RMSE scale.
                base_scores = _load_array(
                    run_dir / "validation" / str(order) / "baseline" / "neg_rmse.npy")
                baseline_rmse = float(-np.median(base_scores)) if base_scores is not None else None
                if fold_lbs and base_scores is not None and len(base_scores) % len(fold_lbs) == 0:
                    blk = len(base_scores) // len(fold_lbs)
                    fold_costs = [
                        (name, -flb / float(-np.median(base_scores[i * blk:(i + 1) * blk])))
                        for i, (name, flb) in enumerate(fold_lbs) if flb is not None
                    ]
                    worst_fold, max_cost_rel = max(fold_costs, key=lambda kv: kv[1])
                    worst_lb = dict(fold_lbs)[worst_fold]
                else:
                    worst_fold, worst_lb = None, lb
                    max_cost_rel = (-lb / baseline_rmse
                                    if lb is not None and baseline_rmse else None)

                rows.append({
                    "re": re_dir.name, **meta, "run_name": run_dir.name,
                    "removal_order": order, "cluster_id": cid,
                    "n_features_removed": len(features),
                    "features_removed": "|".join(features),
                    "n_folds": max(len(fold_lbs), 1),
                    "lower_bound": lb, "worst_fold_lower_bound": worst_lb,
                    "worst_fold": worst_fold,
                    "passed": bool(_load_scalar(cand_dir / "non_inferior.npy")),
                    "margin_abs": _load_scalar(cand_dir / "margin.npy"),
                    "alpha": _load_scalar(cand_dir / "alpha.npy"),
                    "baseline_rmse": baseline_rmse,
                    "max_cost_rel": max_cost_rel,
                })

    return pd.DataFrame(rows)


PAPER_RES = ["re1", "re2", "re3", "re4"]


def _paper_view(loader, res: str | None = None):
    """Merge archive and filtered re-runs: wind forecast_available from renewables_avail."""
    parts = []
    for re_name in ([res] if res else PAPER_RES):
        for root, keep_wind_fa in [("renewables", False), ("renewables_avail", True)]:
            out = loader(re_name, root)
            frames = out if isinstance(out, tuple) else (out,)
            sel = []
            for df in frames:
                if len(df):
                    wind_fa = (df.domain == "wind") & (df.fs_type == "forecast_available")
                    df = df[wind_fa if keep_wind_fa else ~wind_fa].assign(source=root)
                sel.append(df)
            parts.append(sel)
    merged = [pd.concat([p[i] for p in parts], ignore_index=True) for i in range(len(parts[0]))]
    return tuple(merged) if len(merged) > 1 else merged[0]


def collect_view(view: str = "archive", res: str | None = None):
    if view == "archive":
        return collect(res)
    return _paper_view(lambda r, root: collect(r, root), res)


def ledger_view(view: str = "archive", res: str | None = None) -> pd.DataFrame:
    if view == "archive":
        return build_ledger(res)
    return _paper_view(lambda r, root: build_ledger(r, root), res)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_collect = sub.add_parser("collect", help="Aggregate run artifacts into CSV tables")
    p_collect.add_argument("--re", default=None, help="Restrict to one family (re1..re4)")
    p_collect.add_argument("--out-dir", default=None,
                        help="Output dir (default: $REPORT_DIR/renewables, or renewables_paper for --view paper)")
    p_collect.add_argument("--view", choices=["archive", "paper"], default="archive")
    p_ledger = sub.add_parser("ledger", help="Removal ledger: certified worst-case cost per CSFS removal")
    p_ledger.add_argument("--re", default=None, help="Restrict to one family")
    p_ledger.add_argument("--out-dir", default=None,
                        help="Output dir (default: $REPORT_DIR/renewables, or renewables_paper for --view paper)")
    p_ledger.add_argument("--view", choices=["archive", "paper"], default="archive")
    args = parser.parse_args()

    default_dir = Paths.REPORT / ("renewables_paper" if args.view == "paper" else "renewables")
    if args.cmd == "collect":
        out_dir = Path(args.out_dir) if args.out_dir else default_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        runs, feats = collect_view(args.view, args.re)
        runs.to_csv(out_dir / "runs.csv", index=False)
        feats.to_csv(out_dir / "features.csv", index=False)
        n_ok = int(runs["complete"].sum()) if len(runs) else 0
        logger.info("Collected %d runs (%d complete) -> %s", len(runs), n_ok, out_dir)
        if len(runs):
            logger.info("\n%s", runs.groupby(["re", "method"]).size().to_string())

    elif args.cmd == "ledger":
        out_dir = Path(args.out_dir) if args.out_dir else default_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger = ledger_view(args.view, args.re)
        ledger.to_csv(out_dir / "removal_ledger.csv", index=False)
        logger.info("Ledger: %d removals from %d runs -> %s",
                    len(ledger), ledger.run_name.nunique() if len(ledger) else 0, out_dir)
        if len(ledger):
            summary = ledger.groupby(["re", "domain", "fs_type", "method"]).agg(
                n_removals=("max_cost_rel", "size"),
                share_passed=("passed", "mean"),
                median_max_cost_rel=("max_cost_rel", "median"),
                p90_max_cost_rel=("max_cost_rel", lambda s: s.quantile(0.9)),
                share_certified_free=("worst_fold_lower_bound", lambda s: (s >= 0).mean()),
            ).round(4)
            summary.to_csv(out_dir / "ledger_summary.csv")
            logger.info("\n%s", summary.to_string())


if __name__ == "__main__":
    main()
