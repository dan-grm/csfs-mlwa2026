#!/usr/bin/env python3
"""
Issue 15: wind forecast_available (fa) renewables results with vs. without the availability filter.

Reads the archived unfiltered runs ($LOGS_DIR/renewables) and the filtered re-runs
($LOGS_DIR/renewables_avail), restricted to wind x forecast_available, and runs the SAME
computation on both ("unfiltered" / "filtered"), using the definitions of report_renewables.py:
rel_rmse = (rmse_median - rmse_allfeat) / rmse_allfeat per (asset, seed); calendar share =
share of runs selecting any DayOfYear/MinuteOfDay feature; two-sided Wilcoxon on paired cells.

Pre-registered expectations (issue 15):
  E1  wind-fa test RMSE drops ~3-5x (all methods incl. all-features).
  E2  calendar selection share drops sharply at K=1 (RE1 wrappers 75-100% -> < 30%).
  E3  RE1: the 13-18% filter-over-wrapper advantage shrinks to a tie (|delta| < 3%);
      csfs-balanced vs SFS tie.
  E4  RE5/RE7: K=3 vs K=1 tie (p > 0.05); CSFS-auto vs all-features and vs SFS tie.
  E5  cost ratios unchanged (CSFS/SFS ~4-5x, CSFS-auto ~13x on wind).

Follow-ups (2026-11-19, after E3/E4 deviated; not pre-registered):
  D8  CSFS-auto at K=1 (RE4) vs all-features / SFS / fixed-budget csfs-balanced on filtered wind fa.
  F1  csfs-balanced vs SFS in every RE1 cell (wind fa filtered, other cells archived), incl. a
      one-sided NI test against a 2% relative-RMSE margin.
  F2  uncertified fallback removals per RE1 csfs-balanced run (iterations where nothing passed NI and
      the best candidate was removed anyway, ``feature_level_none_non-inferior_iteration``) and their
      Spearman correlation with the F1 gap.

    uv run src/analyze_avail_filter.py --out report/renewables_avail
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).parent.resolve()))

import pickle  # noqa: E402

from analyze_renewables import collect  # noqa: E402
from config.constants import Paths  # noqa: E402
from report_renewables import CAL_FEATURES  # noqa: E402

KEY = ["asset", "seed"]
WRAPPERS = ["csfs-quality", "csfs-balanced", "csfs-fast", "sfs-backward"]
FILTERS = ["f_value", "mutual_info", "stability"]
RE1_METHODS = WRAPPERS + FILTERS + ["mrmr", "boruta", "powershap"]


def _wil(d: pd.Series) -> dict:
    d = d.dropna()
    p = float(wilcoxon(d).pvalue) if len(d) >= 2 and (d != 0).any() else 1.0
    return {"n": int(len(d)), "median": float(d.median()), "mean": float(d.mean()),
            "wilcoxon_p": p, "n_negative": int((d < 0).sum())}


def load(root: str, collected: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, feats = collected if collected is not None else collect(root=root)
    sel = (runs.domain == "wind") & (runs.fs_type == "forecast_available") & runs.complete
    runs = runs[sel & runs.re.isin([f"re{i}" for i in range(1, 8)])].copy()
    feats = feats[(feats.domain == "wind") & (feats.fs_type == "forecast_available")].copy()
    return runs, feats


def rel_to_allfeat(frame: pd.DataFrame, ref_frame: pd.DataFrame) -> pd.DataFrame:
    ref = ref_frame[ref_frame.method == "allfeat"].set_index(KEY)["rmse_median"]
    out = frame[frame.method != "allfeat"].copy()
    out["rel_rmse"] = (out.rmse_median - out.set_index(KEY).index.map(ref).values) / out.set_index(KEY).index.map(ref).values
    return out


def calendar_share(feats: pd.DataFrame, re_: str, methods=None, windows=("C",)) -> pd.Series:
    f = feats[(feats.re == re_) & feats.window.isin(windows)]
    if methods is not None:
        f = f[f.method.isin(methods)]
    has = f.assign(c=f.feature.isin(CAL_FEATURES)).groupby(["method", "asset", "seed", "window"])["c"].any()
    return has.groupby("method").mean()


def analyse(runs: pd.DataFrame, feats: pd.DataFrame) -> dict:
    res = {}
    re1 = runs[runs.re == "re1"]
    rel1 = rel_to_allfeat(re1, re1)

    # E2 calendar share (RE1, K=1)
    res["E2_calendar_share_re1"] = calendar_share(feats, "re1").round(3).to_dict()

    # E3 RE1 rel_rmse per method, filter vs wrapper gap, csfs-balanced vs sfs
    per_m = rel1.groupby("method")["rel_rmse"].mean()
    res["E3_rel_rmse_re1"] = per_m.round(4).to_dict()
    res["E3_wrapper_mean"] = float(per_m[WRAPPERS].mean())
    res["E3_filter_mean"] = float(per_m[FILTERS].mean())
    res["E3_filter_minus_wrapper"] = res["E3_filter_mean"] - res["E3_wrapper_mean"]
    piv = rel1.pivot_table(index=KEY, columns="method", values="rel_rmse")
    res["E3_csfs_balanced_vs_sfs"] = _wil(piv["csfs-balanced"] - piv["sfs-backward"])
    blk = (piv["csfs-balanced"] - piv["sfs-backward"]).groupby("asset").mean()
    res["E3_wtl_blocks_1pct"] = {"wins": int((blk < -0.01).sum()), "ties": int((blk.abs() <= 0.01).sum()),
                                 "losses": int((blk > 0.01).sum())}

    # E4a RE5: K=3 (csfs-balanced-robust) vs K=1 (RE1 csfs-balanced), same asset/seed
    re5 = runs[runs.re == "re5"]
    rel5 = rel_to_allfeat(re5, re1).set_index(KEY)["rel_rmse"]
    k1 = piv["csfs-balanced"]
    res["E4a_re5_K3_minus_K1"] = _wil(rel5 - k1.reindex(rel5.index))
    res["E4a_re5_K3_minus_sfs"] = _wil(rel5 - piv["sfs-backward"].reindex(rel5.index))

    # E4b RE7: adaptive K=3 vs K=1 per window (A/B from re7, C: re7 K3 vs re4 K1); pairwise rel RMSE
    re7, re4 = runs[runs.re == "re7"], runs[runs.re == "re4"]
    k3 = re7[re7.method == "csfs-adaptive-robust"].set_index(KEY + ["window"])["rmse_median"]
    k1w = pd.concat([re7[re7.method == "csfs-balanced-adaptive"],
                     re4.assign(window="C")]).set_index(KEY + ["window"])["rmse_median"]
    d = ((k3 - k1w.reindex(k3.index)) / k1w.reindex(k3.index)).dropna()
    res["E4b_re7_K3_vs_K1_by_window"] = {w: _wil(d.xs(w, level="window")) for w in ["A", "B", "C"]
                                         if w in d.index.get_level_values("window")}
    res["E4b_re7_K3_vs_K1_pooled"] = _wil(d)

    # E4c CSFS-auto (re7 window C) vs all-features and vs SFS (re1)
    auto = rel_to_allfeat(re7[(re7.method == "csfs-adaptive-robust") & (re7.window == "C")], re1).set_index(KEY)["rel_rmse"]
    res["E4c_auto_vs_allfeat"] = _wil(auto)
    res["E4c_auto_minus_sfs"] = _wil(auto - piv["sfs-backward"].reindex(auto.index))
    res["E4c_auto_n_selected_median"] = float(re7[(re7.method == "csfs-adaptive-robust") & (re7.window == "C")].n_selected.median())

    # RE6 (extra): robust vs balanced / sfs per rolling window (pairwise rel RMSE)
    re6 = runs[runs.re == "re6"]
    p6 = re6.pivot_table(index=KEY + ["window"], columns="method", values="rmse_median")
    res["RE6_robust_vs_balanced"] = {w: _wil(((p6["csfs-balanced-robust"] - p6["csfs-balanced"]) / p6["csfs-balanced"]).xs(w, level="window"))
                                     for w in sorted(p6.index.get_level_values("window").unique())}
    res["RE6_robust_vs_sfs"] = {w: _wil(((p6["csfs-balanced-robust"] - p6["sfs-backward"]) / p6["sfs-backward"]).xs(w, level="window"))
                                for w in sorted(p6.index.get_level_values("window").unique())}
    res["RE7_calendar_share_auto_K3_vs_K1_windowC"] = {
        "K3": float(calendar_share(feats, "re7", ["csfs-adaptive-robust"]).get("csfs-adaptive-robust", np.nan)),
        "K1": float(calendar_share(feats, "re4", ["csfs-balanced-adaptive"]).get("csfs-balanced-adaptive", np.nan)),
    }

    # E5 cost (median FS runtime, wind fa)
    rt = runs.groupby(["re", "method"])["fs_runtime"].median()
    res["E5_runtime_median_s"] = {f"{a}/{b}": float(v) for (a, b), v in rt.items()}
    res["E5_sfs_over_csfs_balanced"] = float(rt[("re1", "sfs-backward")] / rt[("re1", "csfs-balanced")])
    res["E5_sfs_over_auto"] = float(rt[("re1", "sfs-backward")] /
                                    re7[(re7.method == "csfs-adaptive-robust") & (re7.window == "C")].fs_runtime.median())

    # D8: CSFS-auto at K=1 = RE4 (relative RMSE pairs, so medians are of ratios - 1)
    r4 = re4.set_index(KEY)["rmse_median"]
    ref = re1.pivot_table(index=KEY, columns="method", values="rmse_median")
    res["D8_re4_vs"] = {b: _wil((r4 / ref[b].reindex(r4.index) - 1)) for b in ["allfeat", "sfs-backward", "csfs-balanced"]}
    rtp = re1.pivot_table(index=KEY, columns="method", values="fs_runtime")["sfs-backward"]
    res["D8_sfs_over_re4_runtime_geomean"] = float(np.exp(np.log(rtp.reindex(r4.index) / re4.set_index(KEY)["fs_runtime"]).mean()))
    res["D8_re4_n_selected_median"] = float(re4.n_selected.median())
    return res


RUN_RE = r"(?P<domain>wind|pv)-(?P<asset>\w+?)_lgbm_(?P<fs_type>digital_twin|forecast_available)_csfs-balanced_seed-(?P<seed>\d+)"


def fallback_counts(logs: Path) -> pd.DataFrame:
    """F2: per RE1 csfs-balanced run, removals made without a passing NI test.

    Wind fa comes from renewables_avail (filtered), every other cell from the archive."""
    import re as _re

    def npy(d, n):
        f = d / f"{n}.npy"
        return np.atleast_1d(np.load(f, allow_pickle=True)).tolist() if f.exists() else []

    rows = []
    for root in ["renewables", "renewables_avail"]:
        for d in sorted((logs / root / "re1").glob("*_csfs-balanced_seed-*")):
            m = _re.fullmatch(RUN_RE, d.name)
            if not m or not (d / "initial_clusters.pkl").exists():
                continue
            if root == "renewables" and m["domain"] == "wind" and m["fs_type"] == "forecast_available":
                continue
            sel = npy(d, "selected_cluster_id")
            fb = set(npy(d, "feature_level_none_non-inferior_iteration"))
            fin = pickle.load(open(d / "final_clusters.pkl", "rb")) if (d / "final_clusters.pkl").exists() else {}
            size = [len(fin.get(c, [None])) for c in sel]
            first = min(fb) if fb else len(sel)
            rows.append({"domain": m["domain"], "fs_type": m["fs_type"], "asset": m["asset"], "seed": int(m["seed"]),
                         "n_start": sum(len(v) for v in pickle.load(open(d / "initial_clusters.pkl", "rb")).values()),
                         "iterations": len(sel), "fallback_iterations": len(fb), "removed": sum(size),
                         "removed_uncertified": sum(s for i, s in enumerate(size) if i in fb),
                         "certified_before_first_fallback": sum(size[:first])})
    df = pd.DataFrame(rows)
    df["uncertified_share"] = df.removed_uncertified / df.removed
    return df


def re1_all_cells(archive: pd.DataFrame, filtered: pd.DataFrame, fb: pd.DataFrame, margin: float = 0.02) -> tuple[dict, pd.DataFrame]:
    """F1 + F2: csfs-balanced vs SFS per RE1 cell and the link to uncertified removals."""
    arc = archive[~((archive.domain == "wind") & (archive.fs_type == "forecast_available"))]
    d = pd.concat([arc, filtered], ignore_index=True)
    d = d[(d.re == "re1") & d.complete & d.method.isin(["csfs-balanced", "sfs-backward"])]
    d = d.assign(asset=d.asset.astype(str).str.replace("^pv-", "", regex=True))
    idx = ["domain", "fs_type", "asset", "seed"]
    p = d.pivot_table(index=idx, columns="method", values=["rmse_median", "r2_mean", "fs_runtime"])
    gap = (p["rmse_median"]["csfs-balanced"] / p["rmse_median"]["sfs-backward"] - 1).rename("gap")
    dr2 = (p["r2_mean"]["csfs-balanced"] - p["r2_mean"]["sfs-backward"]).rename("delta_r2")
    rt = (p["fs_runtime"]["sfs-backward"] / p["fs_runtime"]["csfs-balanced"]).rename("sfs_over_csfs_runtime")
    m = pd.concat([gap, dr2, rt], axis=1).reset_index().merge(fb.assign(asset=fb.asset.astype(str)), on=idx)

    res = {"cells": {}}
    for (dom, ft), g in m.groupby(["domain", "fs_type"]):
        per_asset = g.groupby("asset").gap.mean()
        res["cells"][f"{dom}_{ft}"] = {
            **_wil(g.gap), "max": float(g.gap.max()), "n_worse": int((g.gap > 0).sum()),
            "assets_worse": f"{int((per_asset > 0).sum())}/{len(per_asset)}",
            "per_asset_gap": per_asset.round(4).to_dict(),
            "ni_margin_p": float(wilcoxon(g.gap - margin, alternative="less").pvalue),
            "delta_r2_mean": float(g.delta_r2.mean()),
            "sfs_over_csfs_runtime_geomean": float(np.exp(np.log(g.sfs_over_csfs_runtime).mean())),
            "fallback_median": g[["n_start", "removed", "fallback_iterations", "removed_uncertified",
                                  "certified_before_first_fallback"]].median().to_dict(),
            "uncertified_share_mean": float(g.uncertified_share.mean()),
            "spearman_gap_share": float(spearmanr(g.uncertified_share, g.gap).statistic),
            "spearman_gap_share_p": float(spearmanr(g.uncertified_share, g.gap).pvalue)}
    res["all"] = {**_wil(m.gap), "ni_margin_p": float(wilcoxon(m.gap - margin, alternative="less").pvalue)}
    for col in ["uncertified_share", "removed_uncertified", "fallback_iterations"]:
        r = spearmanr(m[col], m.gap)
        res[f"spearman_gap_{col}"] = {"rho": float(r.statistic), "p": float(r.pvalue)}
    bins = pd.cut(m.uncertified_share, [-0.01, 0.25, 0.5, 1.0])
    res["gap_by_uncertified_share"] = {str(k): {"n": int(len(g)), "median": float(g.median())}
                                       for k, g in m.gap.groupby(bins, observed=True)}
    return res, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report/renewables_avail")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    archive = collect(root="renewables")
    new_runs, new_feats = load("renewables_avail")
    old_runs, old_feats = load("renewables", archive)
    # restrict the archive to exactly the re-run cells (re, method, window, asset, seed)
    cell = ["re", "method", "window", "asset", "seed"]
    old_runs = old_runs.merge(new_runs[cell].drop_duplicates(), on=cell)
    new_runs.to_csv(out / "runs_filtered.csv", index=False)
    old_runs.to_csv(out / "runs_unfiltered_matched.csv", index=False)

    # E1: RMSE ratio filtered / unfiltered, RE1, per method (paired asset x seed)
    a = new_runs[new_runs.re == "re1"].set_index(["method"] + KEY)["rmse_median"]
    b = old_runs[old_runs.re == "re1"].set_index(["method"] + KEY)["rmse_median"]
    ratio = (a / b.reindex(a.index)).dropna()
    e1 = ratio.groupby("method").apply(lambda s: float(np.exp(np.log(s).mean())))

    res = {"n_filtered": int(len(new_runs)), "n_unfiltered_matched": int(len(old_runs)),
           "E1_rmse_ratio_filtered_over_unfiltered_geomean": e1.round(3).to_dict(),
           "E1_overall_geomean": float(np.exp(np.log(ratio).mean())),
           "filtered": analyse(new_runs, new_feats),
           "unfiltered": analyse(old_runs, old_feats)}
    fb = fallback_counts(Paths.LOGS)
    fb.to_csv(out / "re1_csfs_fallback.csv", index=False)
    res["F1_F2_re1_all_cells"], merged = re1_all_cells(archive[0], new_runs, fb)
    merged.to_csv(out / "re1_csfs_fallback_vs_gap.csv", index=False)
    with open(out / "avail_filter_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)

    F, U = res["filtered"], res["unfiltered"]
    print(f"runs filtered={res['n_filtered']} unfiltered(matched)={res['n_unfiltered_matched']}")
    print(f"\nE1 RMSE filtered/unfiltered (geomean, RE1): overall {res['E1_overall_geomean']:.3f}")
    print("   ", res["E1_rmse_ratio_filtered_over_unfiltered_geomean"])
    print("\nE2 calendar share RE1 (unfiltered -> filtered)")
    for m in RE1_METHODS:
        print(f"   {m:14s} {U['E2_calendar_share_re1'].get(m, 0):.2f} -> {F['E2_calendar_share_re1'].get(m, 0):.2f}")
    print("\nE3 RE1 mean rel RMSE vs all-features (unfiltered -> filtered)")
    for m in RE1_METHODS:
        print(f"   {m:14s} {U['E3_rel_rmse_re1'][m]:+.3f} -> {F['E3_rel_rmse_re1'][m]:+.3f}")
    print(f"   filter - wrapper: {U['E3_filter_minus_wrapper']:+.3f} -> {F['E3_filter_minus_wrapper']:+.3f}")
    for k in ["E3_csfs_balanced_vs_sfs", "E3_wtl_blocks_1pct", "E4a_re5_K3_minus_K1", "E4a_re5_K3_minus_sfs",
              "E4b_re7_K3_vs_K1_pooled", "E4b_re7_K3_vs_K1_by_window", "E4c_auto_vs_allfeat", "E4c_auto_minus_sfs",
              "E4c_auto_n_selected_median", "RE6_robust_vs_balanced", "RE6_robust_vs_sfs",
              "RE7_calendar_share_auto_K3_vs_K1_windowC", "E5_sfs_over_csfs_balanced", "E5_sfs_over_auto"]:
        print(f"\n{k}\n   unfiltered: {_fmt(U[k])}\n   filtered:   {_fmt(F[k])}")
    print("\nD8 CSFS-auto K=1 (RE4), filtered wind fa, RMSE ratio - 1:")
    for b, v in F["D8_re4_vs"].items():
        print(f"   vs {b:14s} {_fmt(v)}")
    print(f"   SFS/RE4 runtime {F['D8_sfs_over_re4_runtime_geomean']:.1f}x, n_selected median {F['D8_re4_n_selected_median']}")
    A = res["F1_F2_re1_all_cells"]
    print("\nF1/F2 RE1 csfs-balanced vs SFS (gap = RMSE ratio - 1) and uncertified fallback removals")
    for c, v in A["cells"].items():
        fbm = v["fallback_median"]
        print(f"   {c:28s} n={v['n']:2d} median={v['median']:+.3f} max={v['max']:+.3f} worse={v['n_worse']}/{v['n']} "
              f"p={v['wilcoxon_p']:.4f} assets_worse={v['assets_worse']} NI2%_p={v['ni_margin_p']:.3g} dR2={v['delta_r2_mean']:+.4f} "
              f"rt={v['sfs_over_csfs_runtime_geomean']:.1f}x | {fbm['n_start']:.0f}->{fbm['removed']:.0f} removed, "
              f"uncertified {fbm['removed_uncertified']:.1f} ({v['uncertified_share_mean']:.0%}), rho={v['spearman_gap_share']:+.2f}")
    print(f"   all: {_fmt(A['all'])} NI2%_p={A['all']['ni_margin_p']:.3g}")
    for k in ["spearman_gap_uncertified_share", "spearman_gap_removed_uncertified", "spearman_gap_fallback_iterations"]:
        print(f"   {k}: rho={A[k]['rho']:.2f} p={A[k]['p']:.2g}")
    print(f"   gap by uncertified share: {A['gap_by_uncertified_share']}")
    print(f"\nWrote {out}")


def _fmt(v):
    if isinstance(v, dict) and "wilcoxon_p" in v:
        return f"n={v['n']} median={v['median']:+.4f} mean={v['mean']:+.4f} p={v['wilcoxon_p']:.3f} neg={v['n_negative']}"
    if isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()):
        return " | ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


if __name__ == "__main__":
    main()
