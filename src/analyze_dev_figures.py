#!/usr/bin/env python3
"""
Scripted versions of three development-phase figures used in the paper (they were made ad hoc
during Q2/Q3; issue 04 requires every paper figure to be regenerated from the archive).

  anchor      report/fs_q3/anchor_validation.{png,csv}
              Q3 (fs_benchmark_results/q3_anchor): csfs_balanced with the `moving` vs the `best`
              NI anchor. Left: test performance minus all-features (lgbm; R2 for regression, the
              grid's scoring metric for classification), seed mean. Right: FS runtime ratio
              best / moving (ratio of seed-mean runtimes).

  drift       report/fs_q2/year_baseline_drift.{png,csv}
              Validation RMSE of the current feature set per CSFS iteration on `year` (the
              iteration-k baseline is the set accepted in iteration k-1). Shows that a per-step
              margin with the `moving` anchor compounds, and that `best` bounds it. Reads the
              FSLogger run dirs: logs/fs_grid/q2/year/csfs_{quality,fast} (moving anchor) and
              logs/fs_grid/q3_anchor/year/csfs_balanced_{moving,best}.

  redundancy  report/fs_q2/redundancy_vs_variant.{png,csv}
              Cost of an aggressive margin, perf(csfs_fast) - perf(csfs_quality) (Q2, lgbm vs
              all-features, seed mean), against two cheap redundancy meta-features: mean absolute
              pairwise Pearson correlation and the effective-rank ratio (number of principal
              components of the correlation matrix explaining 90% of variance / number of
              features). Meta-features are read from paper/benchmark_meta_features.csv; with
              --recompute-meta they are recomputed from the datasets (rows capped at the Q2 grid's
              max_rows, constant columns dropped) and that file is rewritten.

  confirmatory-meta
              paper/confirmatory_meta_features.csv: the same meta-features for the held-out
              OpenML-CTR23 suite (exp_configs/fs_grid_confirmatory.yaml), plus OpenML data_id,
              uncapped row count and the pre-registered scoring metric. Needs the datasets.

    uv run src/analyze_dev_figures.py --logs-root $LOGS_DIR/fs_grid
    uv run src/analyze_dev_figures.py --only redundancy --recompute-meta   # needs the datasets
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from analyze_fs_benchmark import load_runs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
META_CSV = REPO / "paper" / "benchmark_meta_features.csv"
Q2_GRID = REPO / "exp_configs" / "fs_grid_q2.yaml"
CONF_GRID = REPO / "exp_configs" / "fs_grid_confirmatory.yaml"
CONF_META_CSV = REPO / "paper" / "confirmatory_meta_features.csv"

from paper_style import GRIDC as GRID, INK, MUTED  # noqa: E402  (colours: see paper_style)


def _reset_rc() -> None:
    """Dataset loaders may change global rcParams (e.g. serif fonts); start each figure clean."""
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})


def _short(ds: str) -> str:
    return ds.replace("correlated_clusters_", "corr_")


def _style(ax) -> None:
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


# --------------------------------------------------------------------------- anchor (Q3)
def anchor_figure(results: Path, out: Path) -> dict:
    runs = load_runs(results)
    runs = runs[runs.config.isin(["csfs_balanced_moving", "csfs_balanced_best"])]
    agg = runs.groupby(["dataset", "config"]).agg(
        perf=("perf_lgbm_vs_all", "mean"), runtime=("runtime_s", "mean"), n=("seed", "size"),
        metric=("perf_metric", "first")).unstack("config")
    tab = pd.DataFrame({
        "metric": agg[("metric", "csfs_balanced_best")],
        "perf_vs_all_moving": agg[("perf", "csfs_balanced_moving")],
        "perf_vs_all_best": agg[("perf", "csfs_balanced_best")],
        "runtime_moving_s": agg[("runtime", "csfs_balanced_moving")],
        "runtime_best_s": agg[("runtime", "csfs_balanced_best")],
        "n_seeds": agg[("n", "csfs_balanced_best")],
    })
    tab["runtime_ratio_best_over_moving"] = tab.runtime_best_s / tab.runtime_moving_s
    out.mkdir(parents=True, exist_ok=True)
    tab.round(5).to_csv(out / "anchor_validation.csv")

    plot_anchor(tab, out / "anchor_validation.png")
    r = tab.runtime_ratio_best_over_moving
    return {"datasets": tab.index.tolist(), "runtime_ratio": r.round(3).to_dict(),
            "perf_moving": tab.perf_vs_all_moving.round(4).to_dict(),
            "perf_best": tab.perf_vs_all_best.round(4).to_dict()}


def plot_anchor(tab: pd.DataFrame, out: Path) -> None:
    """Two panels: (a) test performance vs. all features per anchor, (b) runtime ratio best / moving.
    `tab` = the anchor_validation.csv table (index = dataset)."""
    from paper_style import ABLATION, BLUE, FULL_W, INK, MUTED, save, style_axes, use_style

    use_style()
    labels = [f"{_short(d)}*" if m != "r2" else _short(d) for d, m in zip(tab.index, tab.metric)]
    x = np.arange(len(tab))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 0.36 * FULL_W))
    w = 0.38
    # moving anchor = the ablation arm that was not adopted: grey, hatched (cf. dashed in the drift figure)
    a1.bar(x - w / 2 - 0.01, tab.perf_vs_all_moving, w, color="white", edgecolor=ABLATION, hatch="/////",
           lw=0.8, label="moving anchor")
    a1.bar(x + w / 2 + 0.01, tab.perf_vs_all_best, w, color=BLUE, label="best anchor (CSFS)")
    a1.axhline(0, color=MUTED, lw=0.6)
    a1.set_xticks(x, labels, rotation=40, ha="right", rotation_mode="anchor")
    a1.set_ylabel("Δ test performance vs. all features")
    a1.set_title("(a) quality", color=INK)
    a1.legend(loc="lower left")
    style_axes(a1)
    r = tab.runtime_ratio_best_over_moving
    a2.bar(x, r, 0.55, color=BLUE)
    a2.set_yscale("log")
    a2.set_yticks([1, 2, 5, 10, 20], ["1×", "2×", "5×", "10×", "20×"])
    a2.minorticks_off()
    a2.axhline(1, color=MUTED, lw=0.6, ls="--")
    for xi, v in zip(x, r):
        a2.text(xi, v * 1.06, f"{v:.1f}×", ha="center", va="bottom", fontsize=7, color=INK)
    a2.set_xticks(x, labels, rotation=40, ha="right", rotation_mode="anchor")
    a2.set_ylabel("selection runtime ratio best / moving")
    a2.set_title("(b) cost", color=INK)
    style_axes(a2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.005, 0.005, "* classification (macro-F1 / accuracy); others R²", fontsize=7, color=MUTED)
    save(fig, out)


# --------------------------------------------------------------------------- drift (year)
DRIFT_ARMS = [  # (log subdir, label); drawn in this order (colours: plot_drift)
    ("q2/year/csfs_quality", "csfs_quality (margin 0, moving)"),
    ("q2/year/csfs_fast", "csfs_fast (5%, moving)"),
    # note: on seed 42 its first-accept path coincides with csfs_fast's (identical curves)
    ("q3_anchor/year/csfs_balanced_moving", "csfs_balanced (2%, moving)"),
    ("q3_anchor/year/csfs_balanced_best", "csfs_balanced (2%, best)"),
]


def _baseline_curve(run_dir: Path) -> np.ndarray:
    val = run_dir / "validation"
    its = sorted(int(p.name) for p in val.iterdir() if p.name.isdigit())
    vals = []
    for i in its:
        f = val / str(i) / "baseline" / "neg_rmse.npy"
        if not f.exists():
            break
        vals.append(-float(np.mean(np.load(f))))
    return np.array(vals)


def drift_figure(logs_root: Path, out: Path) -> dict:
    rows, curves = [], {}
    for sub, label in DRIFT_ARMS:
        for run_dir in sorted((logs_root / sub).glob("seed*")):
            c = _baseline_curve(run_dir)
            curves[(label, run_dir.name)] = c
            rows += [{"arm": label, "seed": run_dir.name, "iteration": i, "val_rmse": v,
                      "drift_rel": v / c[0] - 1} for i, v in enumerate(c)]
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "year_baseline_drift.csv", index=False)

    plot_drift(df, out / "year_baseline_drift.png")
    final = df.groupby(["arm", "seed"]).drift_rel.last().groupby("arm").agg(["mean", "max"])
    return {"final_drift_rel": final.round(4).to_dict(orient="index")}


# paper names of the drift arms (keys = the `arm` column of year_baseline_drift.csv)
DRIFT_LABELS = {
    "csfs_quality (margin 0, moving)": "margin 0%, moving",
    "csfs_fast (5%, moving)": "margin 5%, moving, collapse",
    "csfs_balanced (2%, moving)": "margin 2%, moving",
    "csfs_balanced (2%, best)": "margin 2%, best (CSFS)",
}


def plot_drift(df: pd.DataFrame, out: Path) -> None:
    """Relative validation-RMSE drift of the current set per iteration: per arm the mean over seeds
    (line) and the min-max range (band), labelled at the right edge with the final mean drift, plus
    dotted reference lines at the 2% and 5% margins. `df` = the year_baseline_drift.csv table.

    Runs stop after different numbers of iterations; a stopped run is held at its final value (its
    selected set no longer changes), so mean and band stay defined up to the arm's longest seed and
    end at the mean final drift. A thin dotted line carries that value on to the label."""
    from paper_style import ABLATION, INK, MUTED, THREE_Q_W, method_color, save, style_axes, use_style

    # arm -> (colour, line style, label y in %; set where two final values are too close for their
    # labels). The locked configs take their method colours; the not-adopted moving-anchor
    # variant of CSFS is the grey dashed ablation arm (as in the anchor-validation figure).
    style = {DRIFT_ARMS[0][1]: (method_color("csfs_quality"), "-", None),
             DRIFT_ARMS[1][1]: (method_color("csfs_fast"), "-", 6.85),
             DRIFT_ARMS[2][1]: (ABLATION, "--", 5.85),
             DRIFT_ARMS[3][1]: (method_color("csfs_balanced"), "-", None)}
    x_end = df.iteration.max()
    use_style()
    fig, ax = plt.subplots(figsize=(THREE_Q_W, 0.40 * THREE_Q_W))
    for m in (2, 5):
        ax.axhline(m, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.text(x_end, m - 0.15, f"{m}% margin", color=MUTED, fontsize=6.5, va="top", ha="right")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    for _, arm in DRIFT_ARMS:
        colour, ls, y_label = style[arm]
        w = df[df.arm == arm].pivot(index="iteration", columns="seed", values="drift_rel").sort_index() * 100
        last = w.dropna(how="all").index.max()
        w = w.loc[:last].ffill()  # hold stopped runs at their final value
        ax.fill_between(w.index, w.min(axis=1), w.max(axis=1), color=colour, alpha=0.22, lw=0, zorder=2)
        mean = w.mean(axis=1)
        ax.plot(mean.index, mean, color=colour, ls=ls, lw=1.5, zorder=3)
        final = mean.iloc[-1]
        ax.plot([last, x_end + 1], [final, final], color=colour, lw=0.8, ls=(0, (1, 1.5)), zorder=3,
                clip_on=False)
        ax.annotate(f"{DRIFT_LABELS[arm]} ({final:.1f}%)", xy=(x_end + 1, final),
                    xytext=(x_end + 2, final if y_label is None else y_label), textcoords="data",
                    va="center", ha="left", fontsize=7, color=INK, annotation_clip=False)
    ax.set_xlim(0, x_end + 1)
    ax.set_xlabel("CSFS iteration")
    ax.set_ylabel("validation RMSE of current\nset vs. all features [%]")
    style_axes(ax, grid="y")
    fig.tight_layout()
    fig.subplots_adjust(right=0.63)  # room for the direct labels
    save(fig, out)


# --------------------------------------------------------------------------- redundancy (Q2)
def compute_meta(grid: Path = Q2_GRID) -> pd.DataFrame:
    from data.benchmarks import get_benchmark

    spec = yaml.safe_load(open(grid))
    rows = []
    for d in spec["datasets"]:
        b = get_benchmark(d["name"])
        X = b.X if d.get("max_rows") is None else b.X.iloc[: d["max_rows"]]
        X = X.loc[:, X.std() > 0].astype(float)
        C = np.corrcoef(X.values.T)
        iu = np.triu_indices_from(C, 1)
        ev = np.sort(np.linalg.eigvalsh(C))[::-1]
        k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
        rows.append({"dataset": d["name"], "task": d.get("task", "regression"), "n_rows": len(X),
                     "n_features": X.shape[1], "mean_abs_corr": float(np.abs(C[iu]).mean()),
                     "eff_rank_ratio": k / X.shape[1]})
    return pd.DataFrame(rows)


def confirmatory_meta(out_csv: Path = CONF_META_CSV) -> pd.DataFrame:
    from data.benchmarks import _OPENML_BENCHMARKS, get_benchmark

    meta = compute_meta(CONF_GRID)
    spec = {d["name"]: d for d in yaml.safe_load(open(CONF_GRID))["datasets"]}
    meta["openml_id"] = [_OPENML_BENCHMARKS[n][0] for n in meta.dataset]
    meta["n_rows_full"] = [len(get_benchmark(n).X) for n in meta.dataset]
    meta["scoring"] = [spec[n].get("scoring", "neg_rmse") for n in meta.dataset]
    meta.to_csv(out_csv, index=False)
    return meta


def redundancy_figure(results: Path, out: Path, recompute: bool) -> dict:
    if recompute:
        meta = compute_meta()
        meta.to_csv(META_CSV, index=False)
    meta = pd.read_csv(META_CSV).set_index("dataset")
    runs = load_runs(results)
    perf = runs.pivot_table(index="dataset", columns="config", values="perf_lgbm_vs_all", aggfunc="mean")
    tab = meta.join(perf[["csfs_fast", "csfs_quality"]], how="inner")
    tab["cost_of_aggression"] = tab.csfs_fast - tab.csfs_quality
    out.mkdir(parents=True, exist_ok=True)
    tab.round(5).to_csv(out / "redundancy_vs_variant.csv")

    _reset_rc()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, xlabel in [
        (axes[0], "mean_abs_corr", "mean |pairwise Pearson correlation|"),
        (axes[1], "eff_rank_ratio", "effective-rank ratio (PCs for 90% var / features)"),
    ]:
        for task, face in [("regression", INK), ("classification", "white")]:  # task type: fill, not hue
            t = tab[tab.task == task]
            ax.scatter(t[col], t.cost_of_aggression, s=36, facecolor=face, edgecolor=INK, lw=1.0,
                       label=task, zorder=3)
        for ds, r in tab.iterrows():
            if abs(r.cost_of_aggression) > 0.03:
                dy = -9 if ds == "eye_movements" else 2  # avoid gesture_phase collision
                ax.annotate(ds, (r[col], r.cost_of_aggression), xytext=(4, dy),
                            textcoords="offset points", fontsize=7, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        ax.set_ylim(-0.17, 0.05)
        rho = spearmanr(tab[col], tab.cost_of_aggression)[0]
        ax.set_xlabel(xlabel)
        ax.set_title(f"Spearman ρ = {rho:+.2f}", color=INK, fontsize=10)
        _style(ax)
    axes[0].set_ylabel("perf(csfs_fast) − perf(csfs_quality)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "redundancy_vs_variant.png", dpi=200)
    plt.close(fig)
    by_task = tab.groupby("task").cost_of_aggression.agg(["mean", "min", "max", "size"])
    return {"spearman_mean_abs_corr": float(spearmanr(tab.mean_abs_corr, tab.cost_of_aggression)[0]),
            "spearman_eff_rank_ratio": float(spearmanr(tab.eff_rank_ratio, tab.cost_of_aggression)[0]),
            "by_task": by_task.round(4).to_dict(orient="index")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "report"), help="Report root (fs_q2/, fs_q3/ go below).")
    ap.add_argument("--results", default=str(REPO / "fs_benchmark_results"))
    ap.add_argument("--logs-root", default=None, help="$LOGS_DIR/fs_grid (needed for 'drift').")
    ap.add_argument("--only", nargs="+", choices=["anchor", "drift", "redundancy", "confirmatory-meta"],
                    default=["anchor", "drift", "redundancy"])
    ap.add_argument("--recompute-meta", action="store_true")
    args = ap.parse_args()
    out, res = Path(args.out), Path(args.results)
    summary = {}
    if "anchor" in args.only:
        summary["anchor"] = anchor_figure(res / "q3_anchor", out / "fs_q3")
    if "drift" in args.only:
        if args.logs_root is None:
            from config.constants import Paths
            args.logs_root = Paths.LOGS / "fs_grid"
        summary["drift"] = drift_figure(Path(args.logs_root), out / "fs_q2")
    if "redundancy" in args.only:
        summary["redundancy"] = redundancy_figure(res / "q2", out / "fs_q2", args.recompute_meta)
    if "confirmatory-meta" in args.only:
        print(confirmatory_meta().to_string())
        if args.only == ["confirmatory-meta"]:
            return
    with open(out / "dev_figures.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
