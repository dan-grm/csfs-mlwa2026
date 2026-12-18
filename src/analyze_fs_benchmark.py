#!/usr/bin/env python3
"""
Aggregate and analyse the feature-selection benchmark sweep.

Loads every per-run JSON produced by ``run_fs_benchmark.py`` (under a results dir laid
out as ``<results_dir>/<dataset>/<config>/seed<seed>.json``) into one tidy DataFrame and
emits the figures/tables for the two study questions:

- **Q1 (configuration):** runtime-vs-performance Pareto frontier over CSFS configs, a
  config summary table, a rank-stability table, and the selection-quality table on the
  synthetic ground-truth benchmarks.
- **Q2 (comparison):** per-dataset performance/runtime pivots, method-level Pareto,
  selection-quality table, and Friedman + Nemenyi **critical-difference diagrams** for
  both predictive performance and runtime.

The CD diagram (Demsar, 2006) is implemented self-contained (no extra dependency).

Usage
-----
    python src/analyze_fs_benchmark.py fs_benchmark_results/q1 --phase q1 --out report/fs_q1
    python src/analyze_fs_benchmark.py fs_benchmark_results/q2 --phase q2 --out report/fs_q2
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

# Nemenyi critical values q_alpha (already divided by sqrt(2)) for alpha=0.05,
# indexed by the number of compared methods k. Standard Demsar (2006) table.
_NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
    10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426,
    17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


_SPAN_SCORED = {"linear_redundant"}
_loadings_cache: dict = {}


def _rescored_selection_quality(r: dict) -> Optional[dict]:
    """
    Span-based selection quality for benchmarks whose redundancy is an exact linear
    combination (see data.benchmarks.selection_scores). Runs written before this scoring
    existed stored name-based scores, which count equally informative linear combinations
    as false positives; they are rescored here from the stored selected_features. The
    generator is deterministic given (seed, n_samples), so the loadings are reproduced exactly.
    """
    name = r.get("benchmark")
    if name not in _SPAN_SCORED or "selected_features" not in r:
        return None
    from data.benchmarks import get_benchmark, selection_scores

    key = (name, r["seed"], r.get("n_rows_full"))
    if key not in _loadings_cache:
        kw = {"random_seed": r["seed"]}
        if r.get("n_rows_full") is not None:
            kw["n_samples"] = r["n_rows_full"]
        _loadings_cache[key] = get_benchmark(name, **kw)
    b = _loadings_cache[key]
    return selection_scores(
        selected_features=r["selected_features"],
        relevant_features=b.relevant_features,
        all_features=b.feature_names,
        redundancy_groups=b.redundancy_groups,
        signal_loadings=b.signal_loadings,
    )


def load_runs(results_dir: Path) -> pd.DataFrame:
    """Load every ``seed*.json`` under results_dir into a tidy DataFrame (one row/run)."""
    rows = []
    for path in sorted(results_dir.glob("*/*/seed*.json")):
        with open(path) as f:
            r = json.load(f)
        config = path.parent.name
        dataset = path.parent.parent.name
        task = r.get("task", "regression")
        row = {
            "dataset": dataset,
            "config": config,
            "fs_method": r.get("fs_method"),
            "task": task,
            "seed": r.get("seed"),
            "runtime_s": r.get("fs_runtime_s"),
            "n_features": r.get("n_features"),
            "n_selected": len(r.get("selected_features", [])),
        }
        # Selection quality (synthetic benchmarks only)
        selq = _rescored_selection_quality(r) or r.get("selection_quality", {})
        for key in ["precision", "recall", "f1", "group_recall", "redundant_picks"]:
            row[f"sel_{key}"] = selq.get(key, np.nan)
        # Downstream performance metric. Regression: r2 (a universal higher-is-better
        # score). Classification: the per-dataset selection metric (r["scoring"], e.g.
        # macro_f1 for imbalanced datasets) so the report evaluates on the same metric
        # that drove selection rather than always accuracy.
        if task == "regression":
            perf_metric = "r2"
        else:
            perf_metric = r.get("scoring") or "accuracy"
        row["perf_metric"] = perf_metric
        sel = r.get("test_scores_selected", {})
        allf = r.get("test_scores_all_features", {})
        for eval_model in r.get("eval_models", list(sel.keys())):
            s = sel.get(eval_model, {})
            a = allf.get(eval_model, {})
            row[f"perf_{eval_model}"] = s.get(perf_metric, np.nan)
            row[f"perf_{eval_model}_all"] = a.get(perf_metric, np.nan)
            # Selected minus all-features (higher = selection helps / does not hurt)
            if perf_metric in s and perf_metric in a:
                row[f"perf_{eval_model}_vs_all"] = s[perf_metric] - a[perf_metric]
            # Keep both classification metrics regardless of which is primary
            if task == "classification":
                row[f"macrof1_{eval_model}"] = s.get("macro_f1", np.nan)
                row[f"accuracy_{eval_model}"] = s.get("accuracy", np.nan)
        rows.append(row)
    if not rows:
        raise SystemExit(f"No run JSONs found under {results_dir}")
    df = pd.DataFrame(rows)
    return df


def _primary_perf_col(df: pd.DataFrame, eval_model: str) -> str:
    return f"perf_{eval_model}_vs_all"


# ---------------------------------------------------------------------------
# Pareto helpers
# ---------------------------------------------------------------------------


def pareto_mask(runtime: np.ndarray, performance: np.ndarray) -> np.ndarray:
    """Boolean mask of Pareto-optimal points minimising runtime, maximising performance."""
    n = len(runtime)
    optimal = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i: not worse on runtime, not worse on perf, strictly better once
            if (runtime[j] <= runtime[i] and performance[j] >= performance[i] and
                    (runtime[j] < runtime[i] or performance[j] > performance[i])):
                optimal[i] = False
                break
    return optimal


# ---------------------------------------------------------------------------
# Critical-difference diagram (Friedman + Nemenyi)
# ---------------------------------------------------------------------------


def average_ranks(pivot: pd.DataFrame, higher_is_better: bool) -> pd.Series:
    """Average rank of each method (column) across datasets (rows). Rank 1 = best."""
    ranks = pivot.rank(axis=1, ascending=not higher_is_better)
    return ranks.mean(axis=0).sort_values()


def nemenyi_cd(k: int, n: int) -> float:
    """Nemenyi critical difference for k methods over n datasets at alpha=0.05."""
    q = _NEMENYI_Q05.get(k)
    if q is None:
        raise ValueError(f"No Nemenyi q-value tabulated for k={k} methods.")
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def cd_diagram(pivot: pd.DataFrame, higher_is_better: bool, title: str, out: Path,
               width: Optional[float] = None, posthoc_only_if_significant: bool = False) -> dict:
    """
    Friedman test + Nemenyi critical-difference diagram over the complete block `pivot`
    (rows = datasets, cols = methods, no NaNs). Returns a small stats dict.

    The figure is drawn at its printed size (`width` inches, default half text width) with the
    paper's method names (default width paper_style.CD_W); `title` is not drawn (captions live in
    the paper) and the Friedman
    statistics go to the returned dict only. Writes <out>.pdf and <out>.png.
    """
    pivot = pivot.dropna(axis=0, how="any")
    n, k = pivot.shape
    if n < 2 or k < 2:
        return {"error": f"need >=2 datasets and >=2 methods, got {pivot.shape}"}
    stat, p = friedmanchisquare(*[pivot[c].to_numpy() for c in pivot.columns])
    ranks = average_ranks(pivot, higher_is_better)
    cd = nemenyi_cd(k, n)
    # With posthoc_only_if_significant, the Nemenyi clique bars are drawn only after a significant
    # Friedman test (alpha = 0.05); otherwise the diagram shows the average ranks alone.
    _draw_cd(ranks, cd, out, width, draw_cliques=not (posthoc_only_if_significant and p >= 0.05))
    return {"friedman_stat": float(stat), "friedman_p": float(p), "cd": float(cd),
            "n_datasets": int(n), "k_methods": int(k),
            "avg_ranks": {m: float(v) for m, v in ranks.items()}}


def _draw_cd(ranks: pd.Series, cd: float, out: Path, width: Optional[float] = None,
             draw_cliques: bool = True) -> None:
    """Demsar-style CD diagram (best rank on the left), laid out in inches at printed size."""
    from paper_style import CD_W, INK, method_label, save, use_style

    use_style()
    W = width or CD_W
    order = ranks.sort_values()                  # ascending: best (lowest) rank first
    k = len(order)
    labels = [f"{method_label(m)} ({rv:.2f})" for m, rv in order.items()]
    rank_vals = order.to_numpy()
    half = (k + 1) // 2                          # better half labelled left, rest right
    n_rows = max(half, k - half)

    # clique bars: groups whose average ranks differ by <= CD (not significantly different);
    # keep maximal cliques only
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and rank_vals[j + 1] - rank_vals[i] <= cd:
            j += 1
        if j > i:
            cliques.append((i, j))
    cliques = [c for c in cliques if not any(o[0] <= c[0] and c[1] <= o[1] and o != c for o in cliques)]
    if not draw_cliques:
        cliques = []

    fs = 8
    row_gap, bar_gap = 0.14, 0.055              # inches
    top = 0.36                                   # space above the rank axis (ticks + CD bar)
    first_row = 0.07 + bar_gap * (len(cliques) + 1)
    H = top + first_row + row_gap * (n_rows - 1) + 0.08
    y_axis = H - top

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # measure label widths to size the side margins
    renderer = fig.canvas.get_renderer()
    widths = []
    for lab in labels:
        t = ax.text(0, 0, lab, fontsize=fs)
        widths.append(t.get_window_extent(renderer).width / fig.dpi)
        t.remove()
    stub = 0.08                                  # horizontal connector beyond the axis ends
    left = max(widths[:half]) + stub + 0.04
    right = (max(widths[half:]) if k > half else 0) + stub + 0.04
    x0, x1 = left, W - right
    if x1 - x0 < 0.8:                            # labels too wide: let the figure grow
        x1 = x0 + 0.8
        ax.set_xlim(0, x1 + right)
    lo, hi = 1, k

    def X(r):
        return x0 + (r - lo) / (hi - lo) * (x1 - x0)

    lw = 0.6
    ax.plot([X(lo), X(hi)], [y_axis, y_axis], color=INK, lw=0.8)
    for r in range(lo, hi + 1):
        ax.plot([X(r), X(r)], [y_axis, y_axis + 0.04], color=INK, lw=0.6)
        ax.text(X(r), y_axis + 0.06, str(r), ha="center", va="bottom", fontsize=fs, color=INK)

    # CD reference bar (top-left); omitted together with the cliques when no post-hoc test applies
    if draw_cliques:
        yc = y_axis + 0.26
        ax.plot([X(lo), X(lo + cd)], [yc, yc], color=INK, lw=1.0)
        for xc in (X(lo), X(lo + cd)):
            ax.plot([xc, xc], [yc - 0.025, yc + 0.025], color=INK, lw=0.6)
        ax.text(X(lo + cd) + 0.05, yc, f"CD = {cd:.2f}", ha="left", va="center", fontsize=fs, color=INK)

    for idx, (lab, rv) in enumerate(zip(labels, rank_vals)):
        if idx < half:
            row, x_edge, ha, dx = idx, x0 - stub, "right", -0.03
        else:
            row, x_edge, ha, dx = idx - half, x1 + stub, "left", 0.03
        y = y_axis - first_row - row_gap * row
        ax.plot([X(rv), X(rv)], [y_axis, y], color=INK, lw=lw)
        ax.plot([X(rv), x_edge], [y, y], color=INK, lw=lw)
        ax.text(x_edge + dx, y, lab, ha=ha, va="center", fontsize=fs, color=INK)

    pad = 0.03
    for level, (i, j) in enumerate(cliques):
        y = y_axis - bar_gap * (level + 1) - 0.02
        ax.plot([X(rank_vals[i]) - pad, X(rank_vals[j]) + pad], [y, y], color=INK,
                lw=2.2, solid_capstyle="round")

    save(fig, out)


# ---------------------------------------------------------------------------
# Q1 / Q2 reports
# ---------------------------------------------------------------------------


Q1_ANCHOR = "anchor_hier_pearson_avg_g3"  # hierarchical, Pearson, average linkage, g=3, bootstrap NI, margin 0


def report_q1(df: pd.DataFrame, out: Path, eval_model: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "q1_runs.csv", index=False)
    perf_col = _primary_perf_col(df, eval_model)

    # Per-config summary across datasets+seeds
    summary = df.groupby("config").agg(
        mean_runtime_s=("runtime_s", "mean"),
        std_runtime_s=("runtime_s", "std"),
        mean_perf_vs_all=(perf_col, "mean"),
        mean_sel_f1=("sel_f1", "mean"),
        mean_redundant_picks=("sel_redundant_picks", "mean"),
        n_runs=("seed", "count"),
    ).reset_index()

    mask = pareto_mask(summary["mean_runtime_s"].to_numpy(),
                       summary["mean_perf_vs_all"].to_numpy())
    summary["pareto_optimal"] = mask
    summary = summary.sort_values("mean_perf_vs_all", ascending=False)
    summary.to_csv(out / "q1_config_summary.csv", index=False)

    # Rank stability: rank configs by performance within each dataset, average the ranks
    perf_pivot = df.pivot_table(index="dataset", columns="config", values=perf_col, aggfunc="mean")
    avg_rank = average_ranks(perf_pivot, higher_is_better=True)
    avg_rank.to_frame("avg_perf_rank").to_csv(out / "q1_rank_stability.csv")

    # Paired comparison of every config against the Q1 anchor (one axis changed at a time)
    if Q1_ANCHOR in perf_pivot.columns:
        from scipy.stats import wilcoxon
        rt_pivot = df.pivot_table(index="dataset", columns="config", values="runtime_s", aggfunc="mean")
        rows = []
        for c in perf_pivot.columns:
            if c == Q1_ANCHOR:
                continue
            d = (perf_pivot[c] - perf_pivot[Q1_ANCHOR]).dropna()
            nz = d[d.abs() > 1e-12]
            ratio = (rt_pivot[c] / rt_pivot[Q1_ANCHOR]).loc[d.index]
            rows.append({
                "config": c, "n_datasets": len(d), "mean_diff": d.mean(), "median_diff": d.median(),
                "max_abs_diff": d.abs().max(),
                "n_wins": int((d > 1e-12).sum()), "n_ties": int((d.abs() <= 1e-12).sum()),
                "n_losses": int((d < -1e-12).sum()),
                # two-sided paired Wilcoxon signed-rank test on the seed-averaged per-dataset scores
                "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) else 1.0,
                "runtime_geomean_ratio": float(np.exp(np.log(ratio).mean())),
            })
        pd.DataFrame(rows).sort_values("config").to_csv(out / "q1_vs_anchor.csv", index=False)

    # Selection quality on synthetic benchmarks (where ground truth exists)
    syn = df[df["sel_f1"].notna()]
    if not syn.empty:
        sel = syn.groupby("config").agg(
            mean_sel_precision=("sel_precision", "mean"),
            mean_sel_recall=("sel_recall", "mean"),
            mean_sel_f1=("sel_f1", "mean"),
            mean_group_recall=("sel_group_recall", "mean"),
            mean_redundant_picks=("sel_redundant_picks", "mean"),
        ).sort_values("mean_sel_f1", ascending=False)
        sel.to_csv(out / "q1_selection_quality.csv")

    # Pareto scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(summary["mean_runtime_s"], summary["mean_perf_vs_all"],
               c=np.where(summary["pareto_optimal"], "tab:red", "tab:gray"), s=40)
    front = summary[summary["pareto_optimal"]].sort_values("mean_runtime_s")
    ax.plot(front["mean_runtime_s"], front["mean_perf_vs_all"], "r--", lw=1, alpha=0.6)
    for _, row in summary.iterrows():
        ax.annotate(row["config"], (row["mean_runtime_s"], row["mean_perf_vs_all"]),
                    fontsize=6, alpha=0.8)
    ax.set_xlabel("mean FS runtime [s] (lower better)")
    ax.set_ylabel(f"mean downstream perf vs. all-features [{eval_model}] (higher better)")
    ax.set_title("Q1: CSFS configuration Pareto frontier")
    fig.tight_layout()
    fig.savefig(out / "q1_pareto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[Q1] {len(summary)} configs. Pareto-optimal:")
    print(front[["config", "mean_runtime_s", "mean_perf_vs_all", "mean_sel_f1"]].to_string(index=False))
    print(f"\n[Q1] Top configs by average performance rank (lower = better):")
    print(avg_rank.head(8).to_string())
    print(f"\nWrote Q1 outputs to {out}")


def _complete_block(df: pd.DataFrame, methods: list[str], value_col: str) -> pd.DataFrame:
    """Pivot (dataset x method) for `methods`, averaged over seeds, dropping incomplete rows."""
    sub = df[df["config"].isin(methods)]
    pivot = sub.pivot_table(index="dataset", columns="config", values=value_col, aggfunc="mean")
    pivot = pivot.reindex(columns=[m for m in methods if m in pivot.columns])
    return pivot.dropna(axis=0, how="any")


def _draw_pareto(ax, summary: pd.DataFrame, annotate: bool, fontsize: float = 7,
                 offsets: Optional[dict] = None) -> None:
    """Methods as points (paper colours/markers); Pareto-optimal ones filled, the front dashed."""
    from paper_style import INK, MUTED, method_label, method_style, style_axes

    front = summary[summary["pareto_optimal"]].sort_values("mean_runtime_s")
    ax.plot(front["mean_runtime_s"], front["mean_perf_vs_all"], color=MUTED, ls="--", lw=0.7, zorder=2)
    for _, row in summary.iterrows():
        st = method_style(row["config"])
        opt = bool(row["pareto_optimal"])
        ax.scatter(row["mean_runtime_s"], row["mean_perf_vs_all"], marker=st["marker"],
                   s=26 if annotate and fontsize >= 7 else 14, zorder=3,
                   facecolors=st["color"] if opt else "white", edgecolors=st["color"], linewidths=0.8)
        if annotate:
            dx, dy, ha = (offsets or {}).get(row["config"], (4, 2, "left"))
            ax.annotate(method_label(row["config"]), (row["mean_runtime_s"], row["mean_perf_vs_all"]),
                        fontsize=fontsize, xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="center", color=INK)
    ax.set_xscale("log")
    style_axes(ax, grid="both")


# label offsets (points) for the aggregated Pareto, to keep the annotations apart
_PARETO_OFFSETS = {
    "csfs_balanced": (0, -9, "center"), "sfs_backward": (6, 6, "left"), "csfs_quality": (6, -7, "left"),
    "csfs_fast": (-6, 4, "right"), "filter_fvalue": (5, 7, "left"), "filter_mutinfo": (6, 0, "left"),
}


def plot_pareto_regression(reg_summary: pd.DataFrame, out: Path) -> None:
    """Aggregated runtime-vs-performance Pareto over the regression datasets (all methods)."""
    from paper_style import THREE_Q_W, save, use_style

    use_style()
    fig, ax = plt.subplots(figsize=(THREE_Q_W, 0.6 * THREE_Q_W))
    _draw_pareto(ax, reg_summary, annotate=True, fontsize=7, offsets=_PARETO_OFFSETS)
    ax.set_xlabel("mean selection runtime [s] (log scale)")
    ax.set_ylabel("mean ΔR² vs. all features")
    x = reg_summary["mean_runtime_s"]
    ax.set_xlim(x.min() / 3, x.max() * 4)
    fig.tight_layout()
    save(fig, out)


def plot_pareto_per_dataset(df: pd.DataFrame, perf_col: str, out: Path) -> None:
    """One Pareto panel per dataset (each in that dataset's own metric)."""
    from paper_style import FULL_W, METRIC_LABELS, MUTED, method_label, method_order, method_style, save, use_style
    from matplotlib.lines import Line2D

    use_style()
    datasets = sorted(df["dataset"].unique())
    ncol = 4
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_W, 0.19 * FULL_W * nrow + 0.5))
    axes = np.atleast_1d(axes).ravel()
    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds]
        metric = sub["perf_metric"].iloc[0]
        g = sub.groupby("config").agg(
            mean_perf_vs_all=(perf_col, "mean"),
            mean_runtime_s=("runtime_s", "mean"),
        ).reset_index()
        g["pareto_optimal"] = pareto_mask(
            g["mean_runtime_s"].to_numpy(), g["mean_perf_vs_all"].to_numpy())
        _draw_pareto(ax, g, annotate=False)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=4))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{ds} ({METRIC_LABELS.get(metric, metric)})", fontsize=8)
    empty = axes[len(datasets):]
    for ax in empty:
        ax.axis("off")
    methods = sorted(df["config"].unique(), key=method_order)
    handles = [Line2D([], [], ls="", marker=method_style(m)["marker"], color=method_style(m)["color"],
                      markerfacecolor=method_style(m)["color"], label=method_label(m)) for m in methods]
    handles.append(Line2D([], [], ls="", marker="o", color=MUTED, markerfacecolor="white",
                          label="open: not Pareto-optimal"))
    fig.supxlabel("selection runtime [s] (log scale)", fontsize=8)
    fig.supylabel("Δ performance vs. all features (dataset metric)", fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    if len(empty):                     # legend in the unused panel slots of the last row
        x0 = empty[0].get_position().x0
        y1 = empty[0].get_position().y1
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x0, y1), ncol=3,
                   handletextpad=0.2, columnspacing=1.0)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    save(fig, out)


def ni_vs_reference(perf: pd.DataFrame, method: str, reference: str, delta: float,
                    alpha: float = 0.05) -> dict:
    """Method-level non-inferiority test of ``method`` against ``reference``.

    ``perf`` is a seed-averaged dataset x config pivot of a higher-is-better score. With the
    per-dataset paired difference d = method - reference, a one-sided Wilcoxon signed-rank
    test of H0: median(d) <= -delta vs H1: median(d) > -delta (on d + delta). Shared by the
    development-suite analysis (Q2) and the confirmatory H1 so both apply the same rule.
    """
    from scipy.stats import wilcoxon

    pair = perf[[method, reference]].dropna()
    d = pair[method] - pair[reference]
    res = wilcoxon(d + delta, alternative="greater")
    return {
        "n_datasets": int(len(d)),
        "median_diff": float(d.median()),
        "mean_diff": float(d.mean()),
        "min_diff": float(d.min()),
        "n_within_delta": int((d >= -delta).sum()),
        "wilcoxon_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "holds": bool(res.pvalue < alpha),
        "per_dataset_diff": {k: float(v) for k, v in d.items()},
    }


NI_DELTA = 0.01  # method-level NI tolerance in perf_vs_all (~seed noise on the dev suite)


def report_ni_vs_sfs(df: pd.DataFrame, perf_col: str, out: Path,
                     method: str = "csfs_balanced", reference: str = "sfs_backward") -> dict:
    """Q2 non-inferiority of CSFS vs SFS (delta = NI_DELTA), with per-dataset evidence.

    Writes ``q2_ni_vs_sfs.csv`` (per dataset: seed mean and SD of both methods, d, within-delta
    flag, win/tie/loss, mean selection runtime of both methods and their ratio) and returns the
    summary for ``q2_stats.json``.
    """
    from scipy.stats import wilcoxon as _wilcoxon

    sub = df[df["config"].isin([method, reference])]
    g = sub.groupby(["dataset", "config"])[perf_col].agg(["mean", "std", "count"]).unstack("config")
    rt =sub.groupby(["dataset", "config"])["runtime_s"].mean().unstack("config")
    perf = g["mean"]
    stats = ni_vs_reference(perf, method, reference, NI_DELTA)
    d = pd.Series(stats.pop("per_dataset_diff"))
    tie_tol = 1e-9
    table = pd.DataFrame({
        "task": sub.groupby("dataset")["task"].first(),
        "budget_k": sub.groupby("dataset")["n_features"].first(),  # n_features = requested budget
        "n_seeds": g["count"][method].astype(int),
        f"{method}_mean": perf[method], f"{method}_sd": g["std"][method],
        f"{reference}_mean": perf[reference], f"{reference}_sd": g["std"][reference],
        "diff": d,
        f"{method}_runtime_s": rt[method], f"{reference}_runtime_s": rt[reference],
        "runtime_ratio": rt[method] / rt[reference],
    }).loc[d.index]
    table["within_delta"] = table["diff"] >= -NI_DELTA
    table["outcome"] = np.select([table["diff"] > tie_tol, table["diff"] < -tie_tol], ["win", "loss"], "tie")
    table.index.name = "dataset"
    table.to_csv(out / "q2_ni_vs_sfs.csv")
    counts = table["outcome"].value_counts()
    stats.update({
        "method": method, "reference": reference, "metric": perf_col, "delta": NI_DELTA,
        "n_wins": int(counts.get("win", 0)), "n_ties": int(counts.get("tie", 0)),
        "n_losses": int(counts.get("loss", 0)),
        "outside_delta": {k: float(v) for k, v in d[d < -NI_DELTA].items()},
        # typical seed-to-seed spread of one method on one dataset (context for delta)
        "median_seed_sd": {m: float(g["std"][m].median()) for m in (method, reference)},
        # runtime: geometric mean of the per-dataset ratio method/reference (<1 = faster)
        "runtime_geomean_ratio": float(np.exp(np.log(table["runtime_ratio"]).mean())),
        "n_faster": int((table["runtime_ratio"] < 1).sum()),
        # two-sided paired Wilcoxon signed-rank test on the per-dataset log runtime ratio
        "runtime_log_wilcoxon_p": float(_wilcoxon(np.log(table["runtime_ratio"])).pvalue),
        "runtime_mean_s": {m: float(rt[m].loc[d.index].mean()) for m in (method, reference)},
    })
    return stats


def report_q2(df: pd.DataFrame, out: Path, eval_model: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "q2_runs.csv", index=False)
    perf_col = f"perf_{eval_model}_vs_all"

    methods = sorted(df["config"].unique())
    reg_datasets = sorted(df[df["task"] == "regression"]["dataset"].unique())

    # Per-dataset pivots
    perf_pivot = df.pivot_table(index="dataset", columns="config", values=perf_col, aggfunc="mean")
    rt_pivot = df.pivot_table(index="dataset", columns="config", values="runtime_s", aggfunc="mean")
    perf_pivot.to_csv(out / "q2_pivot_performance.csv")
    rt_pivot.to_csv(out / "q2_pivot_runtime.csv")

    # Method groups for the CD diagrams:
    #  - task-agnostic methods (CSFS configs, SFS, filters) over ALL datasets
    #  - all methods over regression datasets only (where the baselines are valid)
    regression_only = {"mrmr", "boruta", "powershap", "stability"}
    agnostic = [m for m in methods if m not in regression_only]

    stats = {}
    # (a) task-agnostic methods, all datasets
    perf_block = _complete_block(df, agnostic, perf_col)
    if perf_block.shape[1] >= 2 and perf_block.shape[0] >= 2:
        stats["cd_performance_all_datasets"] = cd_diagram(
            perf_block, higher_is_better=True,
            title="Q2: downstream performance (task-agnostic methods, all datasets)",
            out=out / "q2_cd_performance_all.png")
        rt_block = _complete_block(df, agnostic, "runtime_s")
        stats["cd_runtime_all_datasets"] = cd_diagram(
            rt_block, higher_is_better=False,
            title="Q2: FS runtime (task-agnostic methods, all datasets)",
            out=out / "q2_cd_runtime_all.png")

    # (b) all methods, regression datasets only
    reg_df = df[df["dataset"].isin(reg_datasets)]
    perf_block_reg = _complete_block(reg_df, methods, perf_col)
    if perf_block_reg.shape[1] >= 2 and perf_block_reg.shape[0] >= 2:
        stats["cd_performance_regression"] = cd_diagram(
            perf_block_reg, higher_is_better=True,
            title="Q2: downstream performance (all methods, regression datasets)",
            out=out / "q2_cd_performance_regression.png")
        rt_block_reg = _complete_block(reg_df, methods, "runtime_s")
        stats["cd_runtime_regression"] = cd_diagram(
            rt_block_reg, higher_is_better=False,
            title="Q2: FS runtime (all methods, regression datasets)",
            out=out / "q2_cd_runtime_regression.png")

    # ---- Pareto diagrams ----------------------------------------------------
    # A cross-dataset MEAN of perf_vs_all is only meaningful when every averaged value
    # is the same metric. The downstream metric is r2 for regression but a per-dataset
    # choice (macro_f1/accuracy) for classification, so a mean over all 17 datasets would
    # mix metric types. We therefore build:
    #   (1) one aggregated Pareto over the REGRESSION datasets only, where every method
    #       (incl. the regression-only literature baselines) is comparable on r2; and
    #   (2) one Pareto PER dataset, where a single metric applies so methods are directly
    #       comparable without any cross-dataset aggregation.
    # The metric-agnostic cross-dataset aggregate lives in the rank-based CD diagrams.
    all_methods = sorted(df["config"].unique())

    def _pareto_summary(frame: pd.DataFrame, methods_subset: list[str]) -> pd.DataFrame:
        pv = _complete_block(frame, methods_subset, perf_col)
        rv = _complete_block(frame, methods_subset, "runtime_s")
        s = pd.DataFrame({
            "config": list(pv.columns),
            "mean_perf_vs_all": pv.mean(axis=0).to_numpy(),
            "mean_runtime_s": rv.mean(axis=0).reindex(pv.columns).to_numpy(),
            "n_datasets": int(pv.shape[0]),
        })
        s["pareto_optimal"] = pareto_mask(
            s["mean_runtime_s"].to_numpy(), s["mean_perf_vs_all"].to_numpy())
        return s

    # (1) Aggregated Pareto over regression datasets, ALL methods (comparable on r2)
    reg_summary = _pareto_summary(reg_df, all_methods)
    reg_summary.to_csv(out / "q2_method_summary_regression.csv", index=False)
    plot_pareto_regression(reg_summary, out / "q2_pareto.png")

    # (2) Per-dataset Pareto grid (each panel uses that dataset's own metric)
    plot_pareto_per_dataset(df, perf_col, out / "q2_pareto_per_dataset.png")

    # Selection quality on synthetic benchmarks, by method
    syn = df[df["sel_f1"].notna()]
    if not syn.empty:
        syn.groupby("config").agg(
            mean_sel_precision=("sel_precision", "mean"),
            mean_sel_recall=("sel_recall", "mean"),
            mean_sel_f1=("sel_f1", "mean"),
            mean_group_recall=("sel_group_recall", "mean"),
            mean_redundant_picks=("sel_redundant_picks", "mean"),
        ).sort_values("mean_sel_f1", ascending=False).to_csv(out / "q2_selection_quality.csv")

    # Method-level non-inferiority of CSFS vs SFS (evidence for the dev-suite RQ1 claim)
    if {"csfs_balanced", "sfs_backward"} <= set(methods):
        stats["ni_vs_sfs"] = report_ni_vs_sfs(df, perf_col, out)

    with open(out / "q2_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[Q2] methods: {methods}")
    for name, s in stats.items():
        if "avg_ranks" in s:
            best = min(s["avg_ranks"], key=s["avg_ranks"].get)
            print(f"  {name}: Friedman p={s['friedman_p']:.2e}, CD={s['cd']:.2f}, best={best}")
    if "ni_vs_sfs" in stats:
        s = stats["ni_vs_sfs"]
        print(f"  ni_vs_sfs: median d={s['median_diff']:+.4f}, within delta={s['n_within_delta']}/"
              f"{s['n_datasets']}, W/T/L={s['n_wins']}/{s['n_ties']}/{s['n_losses']}, p={s['p_value']:.4f}")
    print(f"Wrote Q2 outputs to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="Sweep results directory (with <dataset>/<config>/seed*.json), "
                                            "or a runs CSV written by an earlier run (e.g. report/fs_q2/q2_runs.csv) "
                                            "to redraw the figures without the raw JSONs.")
    parser.add_argument("--phase", choices=["q1", "q2"], required=True)
    parser.add_argument("--out", required=True, help="Output directory for tables and figures.")
    parser.add_argument("--eval-model", default="lgbm", help="Eval model whose downstream score drives the analysis.")
    parser.add_argument("--exclude-configs", nargs="*", default=[],
                        help="Config names to drop (e.g. csfs_balanced_tight: Q4 shares the q2 dir, Q2 excludes it).")
    args = parser.parse_args()

    src = Path(args.results_dir)
    df = pd.read_csv(src) if src.suffix == ".csv" else load_runs(src)
    df = df[~df.config.isin(args.exclude_configs)].reset_index(drop=True)
    out = Path(args.out)
    if args.phase == "q1":
        report_q1(df, out, args.eval_model)
    else:
        report_q2(df, out, args.eval_model)


if __name__ == "__main__":
    main()
