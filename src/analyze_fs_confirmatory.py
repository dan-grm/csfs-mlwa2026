#!/usr/bin/env python3
"""
Pre-registered analysis of the held-out confirmatory benchmark (issue 08 / X4).

Hypotheses (fixed in .scratch/final-paper-experiments/issues/08-*.md before launch):

- H1  non-inferior to SFS: one-sided Wilcoxon signed-rank (alpha = 0.05) on the
      per-dataset paired difference d = csfs_balanced - sfs_backward of
      ``perf_lgbm_vs_all``, H0: median(d) <= -delta vs H1: median(d) > -delta, delta = 0.01.
      Re-applied to the Q2 development data for consistency.
- H2  cheaper than SFS: geometric-mean runtime ratio csfs_balanced / sfs_backward <= 0.5.
- H3  better than filters / literature baselines: Friedman + Nemenyi over all arms;
      csfs_balanced ranks above every filter and literature baseline (Nemenyi-significant
      vs filter_fvalue and filter_mutinfo expected; direction only for the others).
- H4  adaptive mode is safe: csfs_balanced_adaptive within delta of all-features
      (perf_lgbm_vs_all >= -delta) on >= 80% of datasets.
- Secondary: csfs_balanced vs csfs_balanced_singletons, X2-style two-sided paired
      Wilcoxon on log runtime and on perf_lgbm_vs_all.

Unit of analysis: dataset (seed-averaged). ``perf_lgbm_vs_all`` = R^2(selected) - R^2(all).

    uv run src/analyze_fs_confirmatory.py --out report/fs_confirmatory
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analyze_fs_benchmark import NI_DELTA, cd_diagram, load_runs, ni_vs_reference

DELTA = NI_DELTA  # 0.01, pre-registered
ALPHA = 0.05
CSFS = "csfs_balanced"
SFS = "sfs_backward"
ADAPTIVE = "csfs_balanced_adaptive"
SINGLETONS = "csfs_balanced_singletons"
FILTERS = ["filter_fvalue", "filter_mutinfo"]
LITERATURE = ["mrmr", "boruta", "powershap", "stability"]
PERF = "perf_lgbm_vs_all"


def per_dataset(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Seed-averaged dataset x config pivot."""
    return df.pivot_table(index="dataset", columns="config", values=col, aggfunc="mean")


def h1(perf: pd.DataFrame) -> dict:
    return ni_vs_reference(perf, CSFS, SFS, DELTA, ALPHA)


def h2(rt: pd.DataFrame) -> dict:
    pair = rt[[CSFS, SFS]].dropna()
    ratio = pair[CSFS] / pair[SFS]
    gm = float(np.exp(np.log(ratio).mean()))
    return {
        "n_datasets": int(len(ratio)),
        "geomean_ratio": gm,
        "speedup": 1.0 / gm,
        "holds": bool(gm <= 0.5),
        "per_dataset_ratio": {k: float(v) for k, v in ratio.items()},
    }


def h3(perf: pd.DataFrame, out: Path) -> dict:
    stats = cd_diagram(perf, higher_is_better=True,
                       title="Confirmatory (CTR23): perf_lgbm_vs_all, all arms",
                       out=out / "confirmatory_cd_performance.png")
    ranks, cd = stats["avg_ranks"], stats["cd"]
    vs = {}
    for b in FILTERS + LITERATURE:
        gap = ranks[b] - ranks[CSFS]
        vs[b] = {"rank_gap": gap, "csfs_ranks_better": gap > 0, "nemenyi_significant": gap > cd}
    stats["vs_baselines"] = vs
    stats["holds_direction_all"] = all(v["csfs_ranks_better"] for v in vs.values())
    stats["holds_significant_filters"] = all(vs[b]["nemenyi_significant"] for b in FILTERS)
    stats["holds"] = stats["holds_direction_all"] and stats["holds_significant_filters"]
    return stats


def h4(perf: pd.DataFrame) -> dict:
    v = perf[ADAPTIVE].dropna()
    within = v >= -DELTA
    return {
        "n_datasets": int(len(v)),
        "n_within_delta": int(within.sum()),
        "share_within_delta": float(within.mean()),
        "holds": bool(within.mean() >= 0.8),
        "per_dataset_vs_all": {k: float(x) for k, x in v.items()},
    }


def secondary(perf: pd.DataFrame, rt: pd.DataFrame) -> dict:
    p = perf[[CSFS, SINGLETONS]].dropna()
    r = rt[[CSFS, SINGLETONS]].dropna()
    dp = p[CSFS] - p[SINGLETONS]
    dr = np.log(r[CSFS]) - np.log(r[SINGLETONS])
    return {
        "perf_median_diff": float(dp.median()),
        "perf_wilcoxon_p": float(wilcoxon(dp).pvalue),
        "runtime_geomean_ratio": float(np.exp(dr.mean())),
        "log_runtime_wilcoxon_p": float(wilcoxon(dr).pvalue),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirmatory-dir", default="fs_benchmark_results/confirmatory")
    ap.add_argument("--q2-dir", default="fs_benchmark_results/q2")
    ap.add_argument("--out", default="report/fs_confirmatory")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_runs(Path(args.confirmatory_dir))
    df.to_csv(out / "confirmatory_runs.csv", index=False)
    perf, rt = per_dataset(df, PERF), per_dataset(df, "runtime_s")
    perf.to_csv(out / "confirmatory_pivot_performance.csv")
    rt.to_csv(out / "confirmatory_pivot_runtime.csv")
    seeds = df.groupby(["dataset", "config"]).size()

    q2 = load_runs(Path(args.q2_dir))
    q2_perf = per_dataset(q2, PERF)
    q2_reg = per_dataset(q2[q2["task"] == "regression"], PERF)

    results = {
        "delta": DELTA, "alpha": ALPHA, "metric": PERF,
        "n_runs": int(len(df)), "seeds_per_cell": sorted(set(seeds.tolist())),
        "H1": h1(perf),
        "H1_q2_all": h1(q2_perf),
        "H1_q2_regression": h1(q2_reg),
        "H2": h2(rt),
        "H3": h3(perf, out),
        "H4": h4(perf),
        "secondary_singletons": secondary(perf, rt),
    }
    with open(out / "confirmatory_hypotheses.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"runs={results['n_runs']}  seeds/cell={results['seeds_per_cell']}  delta={DELTA}")
    for k in ["H1", "H1_q2_all", "H1_q2_regression"]:
        r = results[k]
        print(f"{k:17s} n={r['n_datasets']:2d} median d={r['median_diff']:+.4f} min d={r['min_diff']:+.4f} "
              f"within δ={r['n_within_delta']}/{r['n_datasets']}  p={r['p_value']:.4f}  holds={r['holds']}")
    r = results["H2"]
    print(f"H2  geomean ratio={r['geomean_ratio']:.3f} (speedup {r['speedup']:.2f}x)  holds={r['holds']}")
    r = results["H3"]
    print(f"H3  Friedman p={r['friedman_p']:.2e} CD={r['cd']:.2f}  holds={r['holds']} "
          f"(direction={r['holds_direction_all']}, filters sig={r['holds_significant_filters']})")
    for m, v in sorted(r["avg_ranks"].items(), key=lambda x: x[1]):
        print(f"      {m:26s} {v:.2f}")
    r = results["H4"]
    print(f"H4  within δ {r['n_within_delta']}/{r['n_datasets']} ({r['share_within_delta']:.0%})  holds={r['holds']}")
    print(f"Secondary: {results['secondary_singletons']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
