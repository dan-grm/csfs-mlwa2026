#!/usr/bin/env python3
"""
Renewables campaign report (A1 performance / A2 domain insights / A3 efficiency + RE3/RE4).

Consumes <dir>/{runs,features}.csv (from analyze_renewables.py collect) and writes figures +
CSV tables into the same directory. Friedman/Nemenyi statistics of every CD diagram are persisted
as JSON (a1_cd_stats.json, re3_cd_stats.json).

Usage:
    uv run ./src/report_renewables.py                                  # archive view, all sections
    uv run ./src/report_renewables.py --dir report/renewables_paper \
        --sections a1 a2 a3 re2 re3                                    # the paper (D8: no RE5-RE7)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from analyze_fs_benchmark import cd_diagram  # noqa: E402  (Friedman + Nemenyi CD diagram)
from config.constants import Paths  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

OUT = Paths.REPORT / "renewables"

RE1_METHODS = [
    "csfs-quality", "csfs-balanced", "csfs-fast", "sfs-backward",
    "f_value", "mutual_info", "mrmr", "boruta", "powershap", "stability",
]
CAL_FEATURES = {"DayOfYear", "MinuteOfDay", "DayOfYear_sin", "DayOfYear_cos",
                "MinuteOfDay_sin", "MinuteOfDay_cos"}
WINDOW_LABELS = {"A": "A\n(6mo)", "B": "B\n(12mo)", "C": "C\n(18mo)"}


def _sig_stars(ax, patches_per_col: int, col_idx: int, i: int, p: float | None) -> None:
    """Draw a `*` above/below bar (col_idx, i) if p < 0.05 (pandas bar plots: patches ordered
    column-major, i.e. all bars of column 0 across the index, then column 1, etc.)."""
    if p is None or p >= 0.05:
        return
    patch = ax.patches[col_idx * patches_per_col + i]
    x = patch.get_x() + patch.get_width() / 2
    y = patch.get_height()
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ax.text(x, y + (0.02 if y >= 0 else -0.05) * span, "*", ha="center", fontsize=13, fontweight="bold")


def _rel_to_allfeat(re1: pd.DataFrame) -> pd.DataFrame:
    """Add rel_rmse = (rmse - rmse_allfeat) / rmse_allfeat per (domain, asset, fs_type, seed)."""
    ref = re1[re1.method == "allfeat"].set_index(["domain", "asset", "fs_type", "seed"])["rmse_median"]
    out = re1[re1.method != "allfeat"].copy()
    out["rmse_ref"] = out.set_index(["domain", "asset", "fs_type", "seed"]).index.map(ref)
    out["rel_rmse"] = (out.rmse_median - out.rmse_ref) / out.rmse_ref
    return out


def a1_performance(re1: pd.DataFrame) -> None:
    rel = _rel_to_allfeat(re1)

    # --- summary table: rel_rmse (% vs all features) per domain x type x method
    tab = rel.groupby(["domain", "fs_type", "method"]).agg(
        rel_rmse_mean=("rel_rmse", "mean"),
        rel_rmse_std=("rel_rmse", "std"),
        fs_runtime_mean=("fs_runtime", "mean"),
    ).reset_index()
    tab.to_csv(OUT / "a1_rel_rmse_summary.csv", index=False)

    # --- per (asset x fs_type) block table averaged over seeds (basis for CD diagrams)
    block = rel.groupby(["domain", "asset", "fs_type", "method"])["rel_rmse"].mean().reset_index()
    block["block"] = block.domain + "-" + block.asset + "/" + block.fs_type.str.replace(
        "forecast_available", "fa").str.replace("digital_twin", "dt")
    block.to_csv(OUT / "a1_block_rel_rmse.csv", index=False)

    # --- CD diagrams (rank on rel_rmse; lower is better -> higher_is_better=False)
    cd_stats = {}
    for scope, frame in [
        ("all", block),
        ("wind", block[block.domain == "wind"]),
        ("pv", block[block.domain == "pv"]),
    ]:
        pivot = frame.pivot_table(index="block", columns="method", values="rel_rmse")
        pivot = pivot[[m for m in RE1_METHODS if m in pivot.columns]].dropna()
        stats = cd_diagram(
            pivot, higher_is_better=False,
            title=f"Renewables RE1 ({scope}): rank by RMSE vs. all-features ({len(pivot)} blocks)",
            out=OUT / f"a1_cd_{scope}.png",
        )
        logger.info("CD %s: friedman_p=%.2e ranks=%s", scope, stats.get("friedman_p", np.nan),
                    {k: round(v, 2) for k, v in stats.get("avg_ranks", {}).items()})
        cd_stats[scope] = {"n_blocks": int(len(pivot)), **stats}
    with open(OUT / "a1_cd_stats.json", "w") as f:
        json.dump(cd_stats, f, indent=2, default=float)

    # --- win/tie/loss csfs-balanced vs sfs-backward per block (tie: |delta| <= 1% rel)
    pv = block.pivot_table(index="block", columns="method", values="rel_rmse")
    d = (pv["csfs-balanced"] - pv["sfs-backward"]).dropna()
    wtl = {"wins": int((d < -0.01).sum()), "ties": int((d.abs() <= 0.01).sum()),
           "losses": int((d > 0.01).sum())}
    pd.Series(wtl).to_csv(OUT / "a1_wtl_csfsbalanced_vs_sfs.csv")
    logger.info("csfs-balanced vs sfs (28 blocks): %s", wtl)


def a2_domain_insights(feats: pd.DataFrame, re1: pd.DataFrame) -> None:
    f1 = feats[feats.re == "re1"]

    # --- selection-frequency heatmaps: feature x method per domain/type
    for (dom, typ), sub in f1.groupby(["domain", "fs_type"]):
        sub = sub[sub.method.isin(RE1_METHODS)]
        n_runs = re1[(re1.domain == dom) & (re1.fs_type == typ)].groupby("method").size()
        freq = (sub.groupby(["feature", "method"]).size().unstack(fill_value=0)
                .div(n_runs, axis=1).fillna(0))
        freq = freq.loc[freq.max(axis=1).sort_values(ascending=False).index]
        freq.to_csv(OUT / f"a2_selection_freq_{dom}_{typ}.csv")
        top = freq.head(25)
        fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(top))))
        im = ax.imshow(top[[m for m in RE1_METHODS if m in top.columns]].values,
                       cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len([m for m in RE1_METHODS if m in top.columns])))
        ax.set_xticklabels([m for m in RE1_METHODS if m in top.columns], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=7)
        fig.colorbar(im, ax=ax, label="selection frequency")
        ax.set_title(f"Feature selection frequency: {dom} / {typ}")
        fig.tight_layout()
        fig.savefig(OUT / f"a2_selection_freq_{dom}_{typ}.png", dpi=200)
        plt.close(fig)

    # --- cross-asset selection stability (mean pairwise Jaccard over assets, per seed)
    rows = []
    for (dom, typ, m, seed), sub in f1.groupby(["domain", "fs_type", "method", "seed"]):
        sets = [set(g.feature) for _, g in sub.groupby("asset")]
        if len(sets) < 2:
            continue
        jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        rows.append({"domain": dom, "fs_type": typ, "method": m, "seed": seed,
                     "jaccard_cross_asset": float(np.mean(jac))})
    stab = pd.DataFrame(rows).groupby(["domain", "fs_type", "method"])["jaccard_cross_asset"].mean().reset_index()
    stab.to_csv(OUT / "a2_cross_asset_jaccard.csv", index=False)

    # --- calendar-feature analysis (wind): share of runs selecting DoY/MoD vs rel_rmse
    rel = _rel_to_allfeat(re1)
    w = f1[f1.domain == "wind"]
    cal = (w.assign(is_cal=w.feature.isin(CAL_FEATURES))
           .groupby(["fs_type", "method", "asset", "seed"])["is_cal"].any().reset_index())
    cal_share = cal.groupby(["fs_type", "method"])["is_cal"].mean().reset_index()
    perf = rel[rel.domain == "wind"].groupby(["fs_type", "method"])["rel_rmse"].mean().reset_index()
    cal_tab = cal_share.merge(perf, on=["fs_type", "method"])
    cal_tab.to_csv(OUT / "a2_wind_calendar_features.csv", index=False)
    logger.info("wind calendar-feature table written")


def a3_efficiency(re1: pd.DataFrame, runs: pd.DataFrame) -> None:
    # --- multi-site total FS cost: sum over all 28 (asset, type) sites of mean-over-seed runtime
    site = re1[re1.method != "allfeat"].groupby(["method", "domain", "asset", "fs_type"])["fs_runtime"].mean()
    total = site.groupby("method").sum().sort_values()
    total.to_csv(OUT / "a3_total_fs_runtime.csv")
    sfs_total = total.get("sfs-backward", np.nan)
    # The figure also shows CSFS-auto (RE4), summed the same way; the CSV keeps the RE1 methods only.
    re4c = runs[(runs.re == "re4") & runs.complete]
    auto = re4c.groupby(["method", "domain", "asset", "fs_type"])["fs_runtime"].mean().groupby("method").sum()
    plot_fleet_runtime(pd.concat([total, auto]).sort_values(), OUT / "a3_total_fs_runtime.png")
    logger.info("A3 totals [h]: %s", (total / 3600).round(2).to_dict())

    # --- RE4 adaptive counts per site
    re4 = runs[runs.re == "re4"].copy()
    if len(re4):
        re4["n_available"] = re4.apply(lambda r: N_FEATURES_TOTAL[(r.domain, r.fs_type)], axis=1)
        agg = re4.groupby(["domain", "asset", "fs_type"]).agg(
            n_selected_mean=("n_selected", "mean"), n_available=("n_available", "first")).reset_index()
        agg["fraction_kept"] = agg.n_selected_mean / agg.n_available
        agg.to_csv(OUT / "a3_adaptive_counts.csv", index=False)
        plot_adaptive_counts(re4, OUT / "a3_adaptive_counts.png")


def plot_fleet_runtime(total: pd.Series, out: Path) -> None:
    """Total selection wall time over the 28 site-tasks per method (a3_total_fs_runtime.csv)."""
    from paper_style import FOUR_FIFTH_W, INK, method_color, method_label, save, style_axes, use_style

    use_style()
    sfs_total = total.get("sfs-backward", np.nan)
    fig, ax = plt.subplots(figsize=(FOUR_FIFTH_W, 0.42 * FOUR_FIFTH_W))
    y = np.arange(len(total))
    ax.barh(y, total.values / 3600, height=0.65, color=[method_color(m) for m in total.index])
    ax.set_yticks(y, [method_label(m) for m in total.index])
    ax.set_xlabel("total selection runtime over 28 asset × scenario tasks [h]")
    for i, (m, v) in enumerate(total.items()):
        ax.text(v / 3600 + total.max() / 3600 * 0.01, i, f"{v / 3600:.2g} h ({v / sfs_total:.2f}× SFS)", va="center",
                fontsize=7.5, color=INK)
    ax.set_xlim(0, total.max() / 3600 * 1.3)
    ax.tick_params(axis="y", length=0)
    style_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, out)


def plot_adaptive_counts(re4: pd.DataFrame, out: Path) -> None:
    """CSFS-auto kept share per asset (dumbbell: wd filled, dt hollow; whiskers = min-max over seeds).

    ``re4`` holds the per-run RE4 rows with an ``n_available`` column; the seed means equal
    ``a3_adaptive_counts.csv``. Assets are sorted by their weather-driven kept share within each domain.
    """
    from matplotlib.ticker import PercentFormatter

    from paper_style import HALF_W, INK, MUTED, method_color, save, style_axes, use_style

    use_style()
    re4 = re4.assign(sc=re4.fs_type.map({"forecast_available": "wd", "digital_twin": "dt"}),
                     share=re4.n_selected / re4.n_available)
    g = re4.groupby(["domain", "asset", "sc"]).share.agg(["mean", "min", "max"]).unstack("sc")
    fig, ax = plt.subplots(figsize=(HALF_W, HALF_W))
    ax.axvspan(0, 0.25, color="0.93", lw=0, zorder=0)
    ax.axvline(0.25, ls="--", c=MUTED, lw=0.8, zorder=1)
    ticks, labels, y = [], [], 0.0
    c = method_color("csfs_auto")  # every point is a CSFS-auto result; domains are told apart by the headers
    for dom, name in [("wind", "Wind"), ("pv", "PV")]:
        sub = g.loc[dom].sort_values(("mean", "wd"), ascending=False)
        ax.text(-0.02, y - 0.1, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontweight="bold", color=INK)
        y += 1
        for asset, row in sub.iterrows():
            ax.plot([row[("mean", "wd")], row[("mean", "dt")]], [y, y], c=c, lw=1.6, alpha=0.35, zorder=2,
                    solid_capstyle="round")
            for sc, off in [("wd", -0.15), ("dt", 0.15)]:   # seed range, wd above / dt below the row
                ax.plot([row[("min", sc)], row[("max", sc)]], [y + off, y + off], c=c, lw=0.7, zorder=2)
            ax.scatter(row[("mean", "wd")], y - 0.15, s=16, color=c, lw=0, zorder=3)
            ax.scatter(row[("mean", "dt")], y + 0.15, s=16, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
            ticks.append(y)
            labels.append(asset)
            y += 1
        y += 0.6
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.6, -1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("kept share of available features")
    ax.text(0.125, 1.0, "fixed\nbudget", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=7, color=MUTED)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", c=INK, ms=4, label="weather-driven (wd)"),
                       plt.Line2D([], [], marker="o", ls="", mfc="white", c=INK, ms=4, label="digital twin (dt)")],
              loc="lower right", bbox_to_anchor=(1, 1.0), borderaxespad=0.2, frameon=False)
    style_axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    save(fig, out)


def re2_model_sensitivity(runs: pd.DataFrame) -> None:
    """RE2: mlp (forecast_available) vs the lgbm RE1 cells for the same methods."""
    rows = []
    for re_name, model, frame in [
        ("re2", "mlp", runs[(runs.re == "re2") & runs.complete]),
        ("re1", "lgbm", runs[(runs.re == "re1") & (runs.fs_type == "forecast_available") & runs.complete]),
    ]:
        ref = frame[frame.method == "allfeat"].set_index(["domain", "asset", "seed"])["rmse_median"]
        sub = frame[frame.method.isin(["csfs-balanced", "sfs-backward", "f_value"])].copy()
        idx = sub.set_index(["domain", "asset", "seed"]).index
        sub["rel_rmse"] = (sub.rmse_median - idx.map(ref).values) / idx.map(ref).values
        sub["model_view"] = model
        rows.append(sub)
    both = pd.concat(rows, ignore_index=True)
    tab = both.groupby(["model_view", "domain", "method"]).agg(
        rel_rmse_mean=("rel_rmse", "mean"), rel_rmse_median=("rel_rmse", "median"),
        fs_runtime_median=("fs_runtime", "median")).round(4)
    tab.to_csv(OUT / "re2_model_sensitivity.csv")
    logger.info("RE2 model sensitivity:\n%s", tab.to_string())


def re5_robust(runs: pd.DataFrame) -> None:
    """RE5: environment-robust NI validation (n_val_folds=3) vs the RE1 cells on the same assets."""
    re5 = runs[(runs.re == "re5") & runs.complete]
    if not len(re5):
        return
    from scipy.stats import wilcoxon

    assets = sorted(re5.asset.unique())
    re1 = runs[(runs.re == "re1") & runs.asset.isin(assets) & runs.complete]
    key = ["domain", "asset", "fs_type", "seed"]
    ref = re1[re1.method == "allfeat"].set_index(key)["rmse_median"]
    comp = pd.concat(
        [re1[re1.method.isin(["csfs-balanced", "sfs-backward", "f_value", "stability"])], re5],
        ignore_index=True,
    )
    idx = comp.set_index(key).index
    comp["rel_rmse"] = (comp.rmse_median - idx.map(ref).values) / idx.map(ref).values
    tab = comp.groupby(["domain", "fs_type", "method"]).agg(
        rel_rmse_mean=("rel_rmse", "mean"), rel_rmse_median=("rel_rmse", "median"),
        fs_runtime_median=("fs_runtime", "median")).round(4)
    tab.to_csv(OUT / "re5_robust_validation.csv")

    piv5 = comp.groupby(["domain", "fs_type", "method"])["rel_rmse"].median().unstack("method")
    piv5.index = piv5.index.map(
        lambda t: f"{t[0]}-{t[1].replace('forecast_available', 'fa').replace('digital_twin', 'dt')}")
    order5 = ["f_value", "stability", "sfs-backward", "csfs-balanced", "csfs-balanced-robust"]
    cols5 = [c for c in order5 if c in piv5.columns]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    piv5[cols5].plot.bar(ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("median rel. RMSE vs all-features")
    ax.set_xlabel("site / feature-set type")
    ax.set_title("RE5: environment-robust NI gate (K=3) vs RE1 baselines")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=7, title="method")
    # clip extreme outliers (e.g. f_value/wind-dt calendar-memorization failure, +86%) and
    # annotate the true value so the K=1 vs K=3 comparison stays legible
    ylo, yhi = -0.2, 0.3
    clipped = False
    for i, site in enumerate(piv5.index):
        for j, m in enumerate(cols5):
            v = piv5.loc[site, m]
            if pd.notna(v) and (v > yhi or v < ylo):
                clipped = True
                patch = ax.patches[j * len(piv5) + i]
                patch.set_height(float(np.clip(v, ylo, yhi)))
                y_text = yhi - 0.015 if v > yhi else ylo + 0.015
                va = "top" if v > yhi else "bottom"
                ax.text(patch.get_x() + patch.get_width() / 2, y_text, f"{v:+.0%}",
                        ha="center", va=va, fontsize=6, rotation=90)
    ax.set_ylim(ylo, yhi)
    if clipped:
        ax.set_title("RE5: environment-robust NI gate (K=3) vs RE1 baselines\n"
                     "(bars beyond the axis are clipped and labeled with their true value)")
    fig.tight_layout()
    fig.savefig(OUT / "re5_robust_validation.png", dpi=200)
    plt.close(fig)
    logger.info("RE5 figure written")

    piv = comp.set_index(key + ["method"])["rel_rmse"].unstack("method")
    stats = {}
    for other in ["csfs-balanced", "sfs-backward"]:
        d = (piv["csfs-balanced-robust"] - piv[other]).dropna()
        stat, p = wilcoxon(d)
        stats[other] = {"n": len(d), "median_diff": float(d.median()),
                        "wilcoxon_p": float(p), "wins": int((d < 0).sum())}
    pd.DataFrame(stats).T.to_csv(OUT / "re5_wilcoxon.csv")
    logger.info("RE5 robust: %s", stats)


def re6_rolling_window(runs: pd.DataFrame, feats: pd.DataFrame) -> None:
    """RE6: rolling-origin outer-evaluation stress test - do RE1/RE5 conclusions hold when the
    final held-out test window is rotated to a different season? W_A/W_B are new runs (6mo/12mo
    train_val); W_C reuses the existing RE1 (csfs-balanced, sfs-backward) + RE5
    (csfs-balanced-robust) results on the same 4 wind turbines/both types, restricted to seeds
    42/43 to match RE6's scope. No allfeat reference exists for the truncated W_A/W_B test sets,
    so comparisons are pairwise vs csfs-balanced and vs sfs-backward directly (not vs allfeat).
    """
    re6 = runs[(runs.re == "re6") & runs.complete].copy()
    if not len(re6):
        return
    from scipy.stats import wilcoxon

    assets = sorted(re6.asset.unique())
    seeds = sorted(re6.seed.unique())
    key = ["domain", "asset", "fs_type", "seed"]

    wc_balanced = runs[(runs.re == "re1") & (runs.method == "csfs-balanced")
                        & runs.asset.isin(assets) & runs.seed.isin(seeds) & runs.complete].copy()
    wc_sfs = runs[(runs.re == "re1") & (runs.method == "sfs-backward")
                  & runs.asset.isin(assets) & runs.seed.isin(seeds) & runs.complete].copy()
    wc_robust = runs[(runs.re == "re5") & (runs.method == "csfs-balanced-robust")
                     & runs.asset.isin(assets) & runs.seed.isin(seeds) & runs.complete].copy()
    wc = pd.concat([wc_balanced, wc_sfs, wc_robust], ignore_index=True)
    wc["window"] = "C"

    all_windows = pd.concat([re6, wc], ignore_index=True)
    all_windows["method"] = all_windows["method"].replace({"csfs-balanced-robust": "robust"})
    all_windows["method"] = all_windows["method"].where(
        all_windows["method"] == "robust",
        all_windows["method"].replace({"csfs-balanced": "balanced", "sfs-backward": "sfs"}))

    piv = all_windows.pivot_table(index=key + ["window"], columns="method", values="rmse_median")

    rows = []
    for other in ["balanced", "sfs"]:
        d = ((piv["robust"] - piv[other]) / piv[other]).dropna()
        rows.append(d.rename(f"robust_vs_{other}"))
    deltas = pd.concat(rows, axis=1).reset_index()
    deltas.to_csv(OUT / "re6_window_deltas.csv", index=False)

    tab = deltas.groupby("window")[["robust_vs_balanced", "robust_vs_sfs"]].agg(["mean", "median", "count"]).round(4)
    tab.to_csv(OUT / "re6_window_summary.csv")
    logger.info("RE6 rolling-window (robust vs balanced/sfs, per window):\n%s", tab.to_string())

    stats = {}
    for window in sorted(deltas.window.unique()):
        sub = deltas[deltas.window == window]
        for other in ["balanced", "sfs"]:
            d = sub[f"robust_vs_{other}"].dropna()
            if len(d) < 2:
                continue
            stat, p = wilcoxon(d)
            stats[(window, other)] = {
                "n": len(d), "median_diff": float(d.median()),
                "wilcoxon_p": float(p), "wins": int((d < 0).sum()),
            }
    pd.DataFrame(stats).T.to_csv(OUT / "re6_window_wilcoxon.csv")
    logger.info("RE6 window Wilcoxon (robust wins = negative delta):\n%s", pd.DataFrame(stats).T.to_string())

    # --- calendar-feature selection share by window x method (wind only); window C reuses
    # re1 (balanced/sfs) + re5 (robust) feature selections on the same assets/seeds, same as
    # the RMSE comparison above.
    wind_re6 = feats[(feats.re == "re6") & (feats.domain == "wind")]
    wind_wc = pd.concat([
        feats[(feats.re == "re1") & feats.method.isin(["csfs-balanced", "sfs-backward"])
              & (feats.domain == "wind") & feats.asset.isin(assets) & feats.seed.isin(seeds)],
        feats[(feats.re == "re5") & (feats.method == "csfs-balanced-robust")
              & (feats.domain == "wind") & feats.asset.isin(assets) & feats.seed.isin(seeds)],
    ], ignore_index=True).assign(window="C")
    wind_all = pd.concat([wind_re6, wind_wc], ignore_index=True)
    cal = wind_all.groupby(["window", "fs_type", "method"]).apply(
        lambda g: g.groupby(["asset", "seed"])["feature"].apply(
            lambda s: bool(CAL_FEATURES & set(s))).mean()
    ).rename("calendar_share").reset_index()
    cal.to_csv(OUT / "re6_calendar_share.csv", index=False)
    logger.info("RE6 calendar-feature share by window:\n%s", cal.to_string())

    # --- combined figure: mechanism generalizes (b) vs payoff concentrated in window C (a)
    med6 = deltas.groupby("window")[["robust_vs_balanced", "robust_vs_sfs"]].median()
    windows6 = list(med6.index)
    cal_mean = cal.groupby(["window", "method"])["calendar_share"].mean().unstack("method")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    med6.rename(index=WINDOW_LABELS).plot.bar(ax=axes[0])
    bar_handles, _ = axes[0].get_legend_handles_labels()
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("median rel. RMSE diff (negative = robust better)")
    axes[0].set_xlabel("rolling window")
    axes[0].set_title("(a) Downstream payoff: robust (K=3) vs balanced/SFS")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(bar_handles, ["vs balanced", "vs SFS"], fontsize=7)
    n6 = len(windows6)
    for col_idx, other in enumerate(["balanced", "sfs"]):
        for i, window in enumerate(windows6):
            info = stats.get((window, other))
            _sig_stars(axes[0], n6, col_idx, i, info["wilcoxon_p"] if info else None)

    cal_mean.rename(index=WINDOW_LABELS).plot.bar(ax=axes[1])
    axes[1].set_ylabel("share of runs selecting a calendar feature")
    axes[1].set_xlabel("rolling window")
    axes[1].set_title("(b) Mechanism: calendar-feature (DoY/MoD) share by window")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=6, title="method", loc="upper right")

    fig.suptitle("RE6: the calendar-suppression mechanism generalizes (b); "
                 "the RMSE payoff is concentrated in window C (a)")
    fig.tight_layout()
    fig.savefig(OUT / "re6_window_generalization.png", dpi=200)
    plt.close(fig)
    logger.info("RE6 figure written")

    # --- FS runtime by window x method (efficiency check across windows)
    rt = all_windows.groupby(["window", "method"])["fs_runtime"].agg(["mean", "median", "sum"]).round(1)
    rt.to_csv(OUT / "re6_runtime_by_window.csv")
    logger.info("RE6 FS runtime by window (seconds):\n%s", rt.to_string())


# Available features per (domain, feature set type) for tree models (circular, not sin/cos-encoded);
# identical across assets. Wind's literature _fa and _dt sets coincide.
N_FEATURES_TOTAL = {("wind", "forecast_available"): 15, ("wind", "digital_twin"): 46,
                    ("pv", "forecast_available"): 20, ("pv", "digital_twin"): 37,
                    ("wind", "literature_minimal_fa"): 1, ("wind", "literature_minimal_dt"): 1,
                    ("wind", "literature_typical_fa"): 6, ("wind", "literature_typical_dt"): 6,
                    ("pv", "literature_minimal_fa"): 1, ("pv", "literature_minimal_dt"): 1,
                    ("pv", "literature_typical_fa"): 4, ("pv", "literature_typical_dt"): 3}


def re7_csfs_auto(runs: pd.DataFrame, feats: pd.DataFrame) -> None:
    """RE7: "CSFS-auto" - adaptive feature count (early stopping) composed with the
    environment-robust NI gate (n_val_folds=3).
    Part 1 (RE7a, window C): csfs-adaptive-robust (K=3) vs RE4 csfs-balanced-adaptive (K=1),
    RE5 csfs-balanced-robust (fixed budget) and RE1 allfeat/sfs-backward on the same
    7 assets x 2 types x 3 seeds; rel_rmse vs the allfeat reference.
    Part 2 (RE7b, windows A/B + reused C): adaptive K=3 vs K=1 per rolling window (wind only)
    - the empirical test of the history-gated n_val_folds "auto" rule.
    """
    re7 = runs[(runs.re == "re7") & runs.complete].copy()
    if not len(re7):
        return
    from scipy.stats import wilcoxon

    key = ["domain", "asset", "fs_type", "seed"]

    # ---------------- Part 1: composition at window C ----------------
    re7c = re7[re7.window == "C"]
    assets = sorted(re7c.asset.unique())
    seeds = sorted(re7c.seed.unique())
    re4 = runs[(runs.re == "re4") & runs.asset.isin(assets) & runs.seed.isin(seeds)
               & runs.complete].copy()
    re5 = runs[(runs.re == "re5") & runs.asset.isin(assets) & runs.seed.isin(seeds)
               & runs.complete].copy()
    re1 = runs[(runs.re == "re1") & runs.asset.isin(assets) & runs.seed.isin(seeds)
               & runs.method.isin(["allfeat", "sfs-backward", "csfs-balanced"])
               & runs.complete].copy()
    comp = pd.concat([re7c, re4, re5, re1], ignore_index=True)

    ref = comp[comp.method == "allfeat"].set_index(key)["rmse_median"]
    comp = comp[comp.method != "allfeat"]
    comp["rmse_ref"] = comp.set_index(key).index.map(ref)
    comp["rel_rmse"] = (comp.rmse_median - comp.rmse_ref) / comp.rmse_ref
    comp["kept_share"] = comp.n_selected / comp.set_index(
        ["domain", "fs_type"]).index.map(N_FEATURES_TOTAL).values

    tab = comp.groupby(["domain", "fs_type", "method"]).agg(
        rel_rmse_mean=("rel_rmse", "mean"), rel_rmse_median=("rel_rmse", "median"),
        n_selected_median=("n_selected", "median"), kept_share_median=("kept_share", "median"),
        fs_runtime_median=("fs_runtime", "median")).round(4)
    tab.to_csv(OUT / "re7_composition.csv")
    logger.info("RE7a composition (window C, rel_rmse vs allfeat):\n%s", tab.to_string())

    piv7c = comp.groupby(["domain", "fs_type", "method"])["rel_rmse"].median().unstack("method")
    kept7c = comp.groupby(["domain", "fs_type", "method"])["kept_share"].median().unstack("method")
    site_labels = piv7c.index.map(
        lambda t: f"{t[0]}-{t[1].replace('forecast_available', 'fa').replace('digital_twin', 'dt')}")
    kept7c.index = site_labels
    piv7c.index = site_labels
    order7c = ["sfs-backward", "csfs-balanced", "csfs-balanced-robust",
               "csfs-balanced-adaptive", "csfs-adaptive-robust"]
    cols7c = [c for c in order7c if c in piv7c.columns]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    piv7c[cols7c].plot.bar(ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("median rel. RMSE vs all-features")
    ax.set_xlabel("site / feature-set type")
    ax.set_title("RE7a: CSFS-auto (adaptive + K=3) composition at window C")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=7, title="method")
    if "csfs-adaptive-robust" in cols7c:
        flag_idx = cols7c.index("csfs-adaptive-robust")
        n7c = len(piv7c)
        for i, site in enumerate(piv7c.index):
            share = kept7c.loc[site, "csfs-adaptive-robust"]
            if pd.notna(share):
                patch = ax.patches[flag_idx * n7c + i]
                x = patch.get_x() + patch.get_width() / 2
                y = patch.get_height()
                ax.text(x, y + (0.006 if y >= 0 else -0.012), f"{share:.0%} kept",
                        ha="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "re7_composition.png", dpi=200)
    plt.close(fig)
    logger.info("RE7a composition figure written")

    piv = comp.pivot_table(index=key, columns="method", values="rel_rmse")
    stats = {}
    for domain in ["wind", "pv", "all"]:
        sub = piv if domain == "all" else piv[piv.index.get_level_values("domain") == domain]
        for other in ["csfs-balanced-adaptive", "csfs-balanced-robust", "sfs-backward",
                      "csfs-balanced"]:
            d = (sub["csfs-adaptive-robust"] - sub[other]).dropna()
            if len(d) < 2:
                continue
            stat, p = wilcoxon(d)
            stats[(domain, other)] = {"n": len(d), "median_diff": float(d.median()),
                                      "wilcoxon_p": float(p), "wins": int((d < 0).sum())}
        # vs allfeat: rel_rmse against 0
        d0 = sub["csfs-adaptive-robust"].dropna()
        if len(d0) >= 2:
            stat, p = wilcoxon(d0)
            stats[(domain, "allfeat")] = {"n": len(d0), "median_diff": float(d0.median()),
                                          "wilcoxon_p": float(p), "wins": int((d0 < 0).sum())}
    pd.DataFrame(stats).T.to_csv(OUT / "re7_composition_wilcoxon.csv")
    logger.info("RE7a Wilcoxon (adaptive-robust vs X, negative = adaptive-robust better):\n%s",
                pd.DataFrame(stats).T.to_string())

    # ---------------- Part 2: adaptive K=3 vs K=1 across rolling windows (wind) ----------------
    k3 = pd.concat([re7[(re7.method == "csfs-adaptive-robust") & (re7.domain == "wind")]],
                   ignore_index=True)
    k1_ab = re7[(re7.method == "csfs-balanced-adaptive") & (re7.domain == "wind")]
    k1_c = re4[re4.domain == "wind"].copy()
    k1_c["window"] = "C"
    k1 = pd.concat([k1_ab, k1_c], ignore_index=True)

    both = pd.concat([k3.assign(k="K3"), k1.assign(k="K1")], ignore_index=True)
    pivw = both.pivot_table(index=key + ["window"], columns="k", values="rmse_median")
    delta = ((pivw["K3"] - pivw["K1"]) / pivw["K1"]).rename("k3_vs_k1").dropna().reset_index()
    delta.to_csv(OUT / "re7_window_deltas.csv", index=False)

    wtab = delta.groupby("window")["k3_vs_k1"].agg(["mean", "median", "count"]).round(4)
    wtab.to_csv(OUT / "re7_window_summary.csv")
    logger.info("RE7b adaptive K=3 vs K=1 per window (negative = K3 better):\n%s", wtab.to_string())

    wstats = {}
    for window in sorted(delta.window.unique()):
        d = delta[delta.window == window]["k3_vs_k1"]
        if len(d) < 2:
            continue
        stat, p = wilcoxon(d)
        wstats[window] = {"n": len(d), "median_diff": float(d.median()),
                          "wilcoxon_p": float(p), "k3_wins": int((d < 0).sum())}
    pd.DataFrame(wstats).T.to_csv(OUT / "re7_window_wilcoxon.csv")
    logger.info("RE7b window Wilcoxon:\n%s", pd.DataFrame(wstats).T.to_string())

    # --- window-generalization figure: K=3 vs K=1 under adaptive stopping (resolves RE6 panel a)
    med7 = delta.groupby("window")["k3_vs_k1"].median()
    windows7 = list(med7.index)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    med7.rename(index=WINDOW_LABELS).plot.bar(ax=ax, color="tab:green")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("median rel. RMSE diff (negative = K=3 better)")
    ax.set_xlabel("rolling window")
    ax.set_title("RE7b: adaptive K=3 vs K=1 by window\n(resolves the RE6 fixed-budget regression)")
    ax.tick_params(axis="x", rotation=0)
    for i, window in enumerate(windows7):
        info = wstats.get(window)
        _sig_stars(ax, 1, 0, i, info["wilcoxon_p"] if info else None)
    fig.tight_layout()
    fig.savefig(OUT / "re7_window_generalization.png", dpi=200)
    plt.close(fig)
    logger.info("RE7b window-generalization figure written")

    # kept share + FS runtime by window x type x K (wind)
    both["kept_share"] = both.n_selected / both.set_index(
        ["domain", "fs_type"]).index.map(N_FEATURES_TOTAL).values
    ks = both.groupby(["window", "fs_type", "k"]).agg(
        n_selected_median=("n_selected", "median"), kept_share_median=("kept_share", "median"),
        fs_runtime_median=("fs_runtime", "median")).round(3)
    ks.to_csv(OUT / "re7_kept_share.csv")
    logger.info("RE7b kept share / runtime by window:\n%s", ks.to_string())

    # calendar-feature selection share (wind): windows A/B from re7 feats, C from re7a + re4
    wind_feats = feats[(feats.domain == "wind")].copy()
    f_ab = wind_feats[(wind_feats.re == "re7") & wind_feats.window.isin(["A", "B"])]
    f_c = pd.concat([
        wind_feats[(wind_feats.re == "re7") & (wind_feats.window == "C")],
        wind_feats[(wind_feats.re == "re4")].assign(window="C"),
    ], ignore_index=True)
    f_all = pd.concat([f_ab, f_c], ignore_index=True)
    f_all["k"] = f_all.method.map({"csfs-adaptive-robust": "K3", "csfs-balanced-adaptive": "K1"})
    cal = f_all.dropna(subset=["k"]).groupby(["window", "fs_type", "k"]).apply(
        lambda g: g.groupby(["asset", "seed"])["feature"].apply(
            lambda s: bool(CAL_FEATURES & set(s))).mean()
    ).rename("calendar_share").reset_index()
    cal.to_csv(OUT / "re7_calendar_share.csv", index=False)
    logger.info("RE7 calendar-feature share by window (adaptive K1 vs K3):\n%s", cal.to_string())


def re3_clustering(runs: pd.DataFrame, re1: pd.DataFrame) -> None:
    """Clustering ablation: RE3 variants vs. the RE1 hierarchical default on the same 5 assets."""
    re3 = runs[runs.re == "re3"].copy()
    if not len(re3):
        return
    re3["variant"] = re3.method.str.replace("csfs-balanced-", "")
    assets = sorted(re3.asset.unique())
    base = re1[(re1.method == "csfs-balanced") & (re1.asset.isin(assets))].copy()
    base["variant"] = "hierarchical (default)"
    both = pd.concat([re3, base], ignore_index=True)

    ref = re1[(re1.method == "allfeat") & (re1.asset.isin(assets))].set_index(
        ["domain", "asset", "fs_type", "seed"])["rmse_median"]
    both["rmse_ref"] = both.set_index(["domain", "asset", "fs_type", "seed"]).index.map(ref)
    both["rel_rmse"] = (both.rmse_median - both.rmse_ref) / both.rmse_ref

    tab = both.groupby("variant").agg(
        rel_rmse_mean=("rel_rmse", "mean"), rel_rmse_std=("rel_rmse", "std"),
        fs_runtime_mean=("fs_runtime", "mean"), n_runs=("rel_rmse", "size")).round(4)
    tab.to_csv(OUT / "re3_clustering_ablation.csv")
    logger.info("RE3 ablation:\n%s", tab.to_string())

    pivot = both.groupby(["variant", "domain", "asset", "fs_type"])["rel_rmse"].mean().reset_index()
    pivot["block"] = pivot.domain + "-" + pivot.asset + "/" + pivot.fs_type
    pivot = pivot.pivot_table(index="block", columns="variant", values="rel_rmse").dropna()
    stats = cd_diagram(pivot, higher_is_better=False,
                       title=f"RE3 clustering ablation ({len(pivot)} blocks)",
                       out=OUT / "re3_cd_clustering.png", posthoc_only_if_significant=True)
    with open(OUT / "re3_cd_stats.json", "w") as f:
        json.dump({"n_blocks": int(len(pivot)), **stats}, f, indent=2, default=float)


SECTIONS = ["a1", "a2", "a3", "re2", "re3", "claims", "valcheck", "re5", "re6", "re7"]


def claims_csfs_auto(runs: pd.DataFrame, margin: float = 0.02) -> None:
    """
    Storyline claim 4a: CSFS-auto (RE4, csfs_balanced + early stopping, K=1) vs all-features and
    vs SFS (RE1), and fixed-budget csfs-balanced vs SFS, per cell and pooled. Paired over
    (domain, asset, fs_type, seed) on rmse_median. Per comparison: relative RMSE (a/b - 1),
    delta R2, two-sided Wilcoxon, and a one-sided Wilcoxon non-inferiority test
    H0: rel >= margin (p < 0.05 -> a is non-inferior to b at the 2% relative margin);
    plus the FS wall-time ratio b/a (geometric mean over pairs, and ratio of totals).
    """
    from scipy.stats import wilcoxon

    key = ["domain", "asset", "fs_type", "seed"]
    ok = runs[runs.complete]
    arms = {
        "csfs_auto": ok[(ok.re == "re4") & (ok.method == "csfs-balanced-adaptive")],
        "all_features": ok[(ok.re == "re1") & (ok.method == "allfeat")],
        "sfs": ok[(ok.re == "re1") & (ok.method == "sfs-backward")],
        "csfs_balanced": ok[(ok.re == "re1") & (ok.method == "csfs-balanced")],
    }
    arms = {k: v.set_index(key) for k, v in arms.items()}

    def compare(a: str, b: str, sel) -> dict:
        A, B = arms[a][sel(arms[a])], arms[b][sel(arms[b])]
        idx = A.index.intersection(B.index)
        A, B = A.loc[idx], B.loc[idx]
        rel = A.rmse_median / B.rmse_median - 1
        out = {"n": int(len(idx)), "rel_rmse_median": float(rel.median()), "rel_rmse_mean": float(rel.mean()),
               "n_a_better": int((rel < 0).sum()),
               "delta_r2_mean": float((A.r2_median - B.r2_median).mean()),
               "wilcoxon_p": float(wilcoxon(rel).pvalue) if (rel != 0).sum() >= 2 else 1.0,
               "ni_p": float(wilcoxon(rel - margin, alternative="less").pvalue) if len(rel) >= 2 else 1.0,
               "n_selected_a_median": float(A.n_selected.median())}
        if b != "all_features":  # all-features runs no selection; its fs_runtime is not a cost
            out["runtime_ratio_b_over_a_geomean"] = float(np.exp((np.log(B.fs_runtime) - np.log(A.fs_runtime)).mean()))
            out["runtime_ratio_b_over_a_total"] = float(B.fs_runtime.sum() / A.fs_runtime.sum())
        return out

    cells = {"all": lambda d: d.index.get_level_values("domain") != ""}
    for dom in ["wind", "pv"]:
        cells[dom] = (lambda dom: lambda d: d.index.get_level_values("domain") == dom)(dom)
        for ft, short in [("forecast_available", "fa"), ("digital_twin", "dt")]:
            cells[f"{dom}_{short}"] = (lambda dom, ft: lambda d: (d.index.get_level_values("domain") == dom)
                                       & (d.index.get_level_values("fs_type") == ft))(dom, ft)
    res = {}
    for cell, sel in cells.items():
        res[cell] = {f"{a}_vs_{b}": compare(a, b, sel) for a, b in
                     [("csfs_auto", "all_features"), ("csfs_auto", "sfs"), ("csfs_balanced", "sfs")]}
    with open(OUT / "claims_csfs_auto.json", "w") as f:
        json.dump({"margin": margin, "cells": res}, f, indent=2)
    rows = [{"cell": c, "comparison": k, **v} for c, d in res.items() for k, v in d.items()]
    tab = pd.DataFrame(rows).round(4)
    tab.to_csv(OUT / "claims_csfs_auto.csv", index=False)
    logger.info("Claim 4a (CSFS-auto):\n%s", tab[["cell", "comparison", "n", "rel_rmse_median", "rel_rmse_mean",
                                                  "n_a_better", "delta_r2_mean", "wilcoxon_p", "ni_p",
                                                  "runtime_ratio_b_over_a_total"]].to_string())


def valcheck_csfs_auto(runs: pd.DataFrame, margin: float = 0.02) -> None:
    """
    Does the NI certificate hold on validation, and how does that compare with test? For each
    CSFS-auto run (RE4): relative validation RMSE of the final set vs the full set (iteration-0
    baseline; later baselines are the accepted candidate's scores, so the last one is the final
    set), against the relative test RMSE vs the paired all-features run (RE1). Reads the
    per-iteration validation arrays from the run logs (``source`` column gives the log root).
    A test-worse-than-validation gap means post-selection validation scores are optimistic
    (best-of-many selection and per-iteration HPO reuse one temporal validation split).
    """
    from scipy.stats import spearmanr, wilcoxon

    key = ["domain", "asset", "fs_type", "seed"]
    ok = runs[runs.complete]
    auto = ok[(ok.re == "re4") & (ok.method == "csfs-balanced-adaptive")]
    allf = ok[(ok.re == "re1") & (ok.method == "allfeat")].set_index(key)
    rows = []
    for r in auto.itertuples():
        run_dir = Paths.LOGS / getattr(r, "source", "renewables") / "re4" / r.run_name / "validation"
        its = sorted(int(p.name) for p in run_dir.iterdir() if p.name.isdigit())
        vals = [-np.load(f) for i in its if (f := run_dir / str(i) / "baseline" / "neg_rmse.npy").exists()]
        k = tuple(getattr(r, c) for c in key)
        if len(vals) == 0 or k not in allf.index:
            continue
        rows.append({**dict(zip(key, k)), "n_iterations": len(vals),
                     "val_rel": vals[-1].mean() / vals[0].mean() - 1,
                     "test_rel": r.rmse_mean / allf.loc[k, "rmse_mean"] - 1})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "valcheck_csfs_auto_runs.csv", index=False)

    def summary(g: pd.DataFrame) -> dict:
        return {"n": int(len(g)), "val_rel_median": float(g.val_rel.median()),
                "n_val_worse_than_margin": int((g.val_rel > margin).sum()),
                "test_rel_median": float(g.test_rel.median()), "n_test_worse": int((g.test_rel > 0).sum()),
                "gap_median": float((g.test_rel - g.val_rel).median()),
                "n_test_gt_val": int((g.test_rel > g.val_rel).sum()),
                "p_test_gt_val": float(wilcoxon(g.test_rel, g.val_rel, alternative="greater").pvalue),
                "spearman_val_test": float(spearmanr(g.val_rel, g.test_rel)[0]),
                "iterations_median": float(g.n_iterations.median())}

    res = {"all": summary(df)}
    for (dom, ft), g in df.groupby(["domain", "fs_type"]):
        res[f"{dom}_{'fa' if ft == 'forecast_available' else 'dt'}"] = summary(g)
    with open(OUT / "valcheck_csfs_auto.json", "w") as f:
        json.dump({"margin": margin, "cells": res}, f, indent=2)
    logger.info("Validation vs test (CSFS-auto):\n%s", pd.DataFrame(res).T.round(4).to_string())


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(OUT), help="Directory with runs.csv/features.csv; outputs go here too.")
    ap.add_argument("--sections", nargs="+", choices=SECTIONS, default=SECTIONS)
    args = ap.parse_args()
    OUT = Path(args.dir)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(OUT / "runs.csv", dtype={"asset": str})
    feats = pd.read_csv(OUT / "features.csv", dtype={"asset": str})
    re1 = runs[(runs.re == "re1") & runs.complete].copy()

    steps = {
        "a1": lambda: a1_performance(re1),
        "a2": lambda: a2_domain_insights(feats, re1),
        "a3": lambda: a3_efficiency(re1, runs),
        "re2": lambda: re2_model_sensitivity(runs),
        "re3": lambda: re3_clustering(runs, re1),
        "claims": lambda: claims_csfs_auto(runs),
        "valcheck": lambda: valcheck_csfs_auto(runs),
        "re5": lambda: re5_robust(runs),
        "re6": lambda: re6_rolling_window(runs, feats),
        "re7": lambda: re7_csfs_auto(runs, feats),
    }
    for name in args.sections:
        steps[name]()
    logger.info("Report written to %s", OUT)


if __name__ == "__main__":
    main()
