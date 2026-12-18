"""Analyse the feature-budget sweep (E1) + CSFS adaptive-count run (E2).

Loads the per-run JSONs written by run_fs_benchmark_grid.py for:
  - the budget sweep  (<dir>/<dataset>/<config>/nf<budget>/seed*.json), and
  - the CSFS adaptive run (<adaptive-dir>/<dataset>/<config>/seed*.json),
and produces:
  - per-dataset perf-vs-budget curves (one line per method), with CSFS's adaptive
    (self-selected) operating point marked as a dot on its own line;
  - a rank-vs-budget table/plot showing the method ORDERING is stable across budgets
    (the answer to "you picked the budget where CSFS wins").

Downstream performance uses each dataset's own metric (r2 for regression, the per-dataset
scoring metric for classification), so values are only ever compared within a dataset.

Usage
-----
    python src/analyze_budget_sweep.py fs_benchmark_results/budget_sweep \
        --adaptive fs_benchmark_results/adaptive --out report/fs_budget --eval-model lgbm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _perf_vs_all(rec: dict, eval_model: str) -> float:
    """Selected-minus-all-features on the dataset's own metric (higher = better)."""
    task = rec.get("task", "regression")
    metric = "r2" if task == "regression" else (rec.get("scoring") or "accuracy")
    sel = rec.get("test_scores_selected", {}).get(eval_model, {})
    allf = rec.get("test_scores_all_features", {}).get(eval_model, {})
    if metric in sel and metric in allf:
        return float(sel[metric] - allf[metric])
    return float("nan")


def _metric_name(rec: dict) -> str:
    return "r2" if rec.get("task") == "regression" else (rec.get("scoring") or "accuracy")


def load_sweep(results_dir: Path, eval_model: str) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*/*/nf*/seed*.json")):
        with open(path) as f:
            rec = json.load(f)
        nfr = rec.get("n_features_requested")
        n_sel = len(rec.get("selected_features", []))
        # Total feature count: recover from a fractional budget; else fall back to n_sel.
        n_total = round(rec["n_features"] / nfr) if isinstance(nfr, float) and 0 < nfr < 1 else None
        rows.append({
            "dataset": rec["benchmark"],
            "config": path.parent.parent.name,
            "budget": float(nfr) if nfr is not None else np.nan,
            "seed": rec.get("seed"),
            "task": rec.get("task"),
            "metric": _metric_name(rec),
            "perf_vs_all": _perf_vs_all(rec, eval_model),
            "runtime_s": rec.get("fs_runtime_s"),
            "n_selected": n_sel,
            "n_total": n_total,
        })
    return pd.DataFrame(rows)


def load_adaptive(adaptive_dir: Path, eval_model: str) -> pd.DataFrame:
    rows = []
    for path in sorted(adaptive_dir.glob("*/*/seed*.json")):
        with open(path) as f:
            rec = json.load(f)
        rows.append({
            "dataset": rec["benchmark"],
            "config": path.parent.name,
            "seed": rec.get("seed"),
            "perf_vs_all": _perf_vs_all(rec, eval_model),
            "n_selected": len(rec.get("selected_features", [])),
        })
    return pd.DataFrame(rows)


def per_dataset_curves(sweep: pd.DataFrame, adaptive: pd.DataFrame, out: Path,
                       eval_model: str) -> None:
    """Perf-vs-budget per dataset (one line per method); CSFS-auto's self-selected operating point
    as a star. Writes budget_curves.{pdf,png}."""
    from matplotlib.lines import Line2D
    from paper_style import FULL_W, METRIC_LABELS, MUTED, method_label, method_order, method_style, save, \
        use_style, style_axes

    use_style()
    datasets = sorted(sweep["dataset"].unique())
    methods = sorted(sweep["config"].unique(), key=method_order)
    # dataset -> n_total (from the sweep) so the adaptive count maps to a budget fraction
    n_total = sweep.dropna(subset=["n_total"]).groupby("dataset")["n_total"].first().to_dict()

    ncol = 4
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_W, 0.19 * FULL_W * nrow + 0.4), squeeze=False)
    axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        sub = sweep[sweep["dataset"] == ds]
        metric = sub["metric"].iloc[0]
        for cfg in methods:
            g = sub[sub["config"] == cfg]
            if g.empty:
                continue
            curve = g.groupby("budget")["perf_vs_all"].mean().sort_index()
            ax.plot(curve.index, curve.values, ms=3, lw=0.9, **method_style(cfg))
        # CSFS adaptive dot at (adaptive_count / n_total, mean perf)
        if not adaptive.empty and ds in n_total:
            a = adaptive[adaptive["dataset"] == ds]
            if not a.empty:
                x = a["n_selected"].mean() / n_total[ds]
                ax.scatter([x], [a["perf_vs_all"].mean()], marker="*", s=60,
                           color=method_style("csfs_auto")["color"], edgecolor="white", lw=0.4, zorder=5)
        ax.axhline(0, color=MUTED, lw=0.6, ls=":")
        ax.set_title(f"{ds} ({METRIC_LABELS.get(metric, metric)})", fontsize=8)
        style_axes(ax, grid="both")
    empty = axes[len(datasets):]
    for ax in empty:
        ax.axis("off")
    handles = [Line2D([], [], ms=3, lw=0.9, label=method_label(m), **method_style(m)) for m in methods]
    if not adaptive.empty:
        handles.append(Line2D([], [], ls="", marker="*", ms=7, color=method_style("csfs_auto")["color"],
                              label="CSFS-auto (own count)"))
    fig.supxlabel("feature budget (fraction of all features)", fontsize=8)
    fig.supylabel("Δ performance vs. all features (dataset metric)", fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    if len(empty):
        fig.legend(handles=handles, loc="upper left", ncol=3, handlelength=2.2, columnspacing=1.0,
                   bbox_to_anchor=(empty[0].get_position().x0, empty[0].get_position().y1))
    else:
        fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    save(fig, out / "budget_curves.png")


def rank_consistency(sweep: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Average rank per method vs. budget, computed WITHIN a consistent dataset set.

    The claim "ordering is budget-independent" holds iff a method's average rank is roughly
    flat across budgets. Datasets are swept on different budget grids (Tier-1: 0.10/0.25/
    0.40/0.55; Tier-2: 0.15/0.40), so we group datasets by their budget set and rank within
    each group separately - comparing ranks across budgets only on a fixed dataset set.
    Within each group, restricts to methods present on every dataset (drops regression-only
    baselines that are absent on classification)."""
    per = (sweep.groupby(["dataset", "budget", "config"])["perf_vs_all"].mean()
           .reset_index())
    ds_budgets = per.groupby("dataset")["budget"].agg(lambda s: tuple(sorted(set(s))))
    out_rows = []
    for grid, datasets in ds_budgets.groupby(ds_budgets).groups.items():
        grid_label = "/".join(f"{b:g}" for b in grid)
        sub_all = per[per["dataset"].isin(datasets)]
        for b in grid:
            sub = sub_all[sub_all["budget"] == b]
            piv = sub.pivot_table(index="dataset", columns="config", values="perf_vs_all")
            piv = piv.dropna(axis=1, how="any")
            ranks = piv.rank(axis=1, ascending=False).mean(axis=0)  # rank 1 = best
            for cfg, r in ranks.items():
                out_rows.append({"grid": grid_label, "budget": b, "config": cfg,
                                 "avg_rank": r, "n_datasets": piv.shape[0]})
    rank_df = pd.DataFrame(out_rows)
    rank_df.to_csv(out / "rank_vs_budget.csv", index=False)
    plot_rank_vs_budget(rank_df, out / "rank_vs_budget.png")
    return rank_df


def plot_rank_vs_budget(rank_df: pd.DataFrame, out: Path) -> None:
    """Average rank per method across budgets, one panel per budget grid (rank_vs_budget.csv).

    Dumbbell plot: methods on y, average rank on x. A grey bar spans each method's best-to-worst
    rank over the budgets (short bar = rank insensitive to the budget); one dot per budget,
    coloured light (small budget) to dark (large) and offset vertically in budget order so tied
    ranks stay visible. Rows are sorted by mean rank over all cells, shared across panels."""
    from matplotlib.lines import Line2D

    from paper_style import FULL_W, GRIDC, NEUTRAL_RAMP, method_label, save, use_style

    use_style()
    grids = list(rank_df["grid"].unique())
    order = rank_df.groupby("config")["avg_rank"].mean().sort_values().index.tolist()  # best on top
    n_methods = rank_df["config"].nunique()
    fig, axes = plt.subplots(1, len(grids), figsize=(FULL_W, 0.34 * FULL_W), sharey=True,
                             squeeze=False, gridspec_kw={"wspace": 0.08})
    for i, (ax, grid) in enumerate(zip(axes.ravel(), grids)):
        gdf = rank_df[rank_df["grid"] == grid]
        budgets = sorted(gdf["budget"].unique())
        # budget is an ordinal setting, not a method: neutral grey ramp, light = small budget
        if len(budgets) > len(NEUTRAL_RAMP):
            raise ValueError(f"{len(budgets)} budgets, but NEUTRAL_RAMP has {len(NEUTRAL_RAMP)} shades")
        ramp = NEUTRAL_RAMP if len(budgets) > 2 else [NEUTRAL_RAMP[1], NEUTRAL_RAMP[-1]]
        colors = dict(zip(budgets, ramp))
        offsets = dict(zip(budgets, np.linspace(-0.18, 0.18, len(budgets))))
        for y, cfg in enumerate(order):
            r = gdf[gdf["config"] == cfg].set_index("budget")["avg_rank"]
            if r.empty:
                continue
            ax.plot([r.min(), r.max()], [y, y], color="0.9", lw=3.5, solid_capstyle="round", zorder=1)
            for b, v in r.items():
                ax.scatter(v, y + offsets[b], s=24, color=colors[b], edgecolor="white",
                           linewidth=0.6, zorder=3)
        n_ds = int(gdf["n_datasets"].iloc[0])
        ax.set_title(f"({chr(97 + i)}) {n_ds} datasets", loc="left")
        ax.set_xlim(1, n_methods)
        ax.set_xticks(range(1, n_methods + 1))
        ax.set_xlabel("average rank (1 = best)")
        ax.set_yticks(range(len(order)), [method_label(m) for m in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", color=GRIDC, lw=0.5)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        handles = [Line2D([], [], ls="", marker="o", ms=4.5, color=colors[b],
                          label=f"{b:.0%} budget" if k == 0 else f"{b:.0%}")
                   for k, b in enumerate(budgets)]
        ax.legend(handles=handles, ncol=len(budgets), loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=7, handletextpad=0.1, columnspacing=0.8, frameon=False)
    save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", help="Budget-sweep results dir (<ds>/<cfg>/nf<b>/seed*.json).")
    ap.add_argument("--adaptive", default=None, help="CSFS adaptive-run results dir.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-model", default="lgbm")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sweep = load_sweep(Path(args.results_dir), args.eval_model)
    if sweep.empty:
        raise SystemExit(f"No sweep runs found under {args.results_dir}")
    adaptive = (load_adaptive(Path(args.adaptive), args.eval_model)
                if args.adaptive else pd.DataFrame())
    sweep.to_csv(out / "budget_runs.csv", index=False)
    if not adaptive.empty:  # lets paper_figures.py redraw budget_curves without the raw JSONs
        adaptive.to_csv(out / "budget_adaptive_runs.csv", index=False)

    per_dataset_curves(sweep, adaptive, out, args.eval_model)
    rank_df = rank_consistency(sweep, out)

    budgets = sorted(sweep["budget"].unique())
    print(f"[budget] {sweep['dataset'].nunique()} datasets, budgets={[f'{b:g}' for b in budgets]}, "
          f"{sweep['config'].nunique()} methods, {len(sweep)} runs")
    for grid, gdf in rank_df.groupby("grid"):
        n_ds = int(gdf["n_datasets"].iloc[0])
        print(f"\nAverage rank by budget (1 = best) - budget grid {grid} ({n_ds} datasets):")
        print(gdf.pivot_table(index="config", columns="budget", values="avg_rank")
              .round(2).to_string())
    if not adaptive.empty:
        print(f"\nCSFS adaptive: {adaptive['dataset'].nunique()} datasets, "
              f"mean selected = {adaptive['n_selected'].mean():.1f} features")
    print(f"\nWrote budget-sweep outputs to {out}")


if __name__ == "__main__":
    main()
