#!/usr/bin/env python3
"""
Pre-registered analysis of the X2 block-strategy ablation (issue 06; framing gate).

Arms (2x2 factorial margin {0, 2%} x blocks {singletons, hierarchical} + random placebo):
  from fs_benchmark_results/q2:        csfs_quality (hier, m0), csfs_balanced (hier, 2%), sfs_backward
  from fs_benchmark_results/x2_blocks: csfs_quality_singletons, csfs_balanced_singletons,
                                       csfs_balanced_random

Analysis (issue 06 "Analysis"), unit = dataset (seed-averaged), perf = ``perf_lgbm_vs_all``:
  1. Speedup decomposition per dataset + overall geometric mean:
     SFS -> singletons m0 -> singletons 2% -> hierarchical 2%.
  2. 2x2 factorial: paired two-sided Wilcoxon on log runtime and on perf, blocks effect at each margin.
  3. Friedman + Nemenyi CD (perf) over the six arms.
  4. Synthetic selection quality (sel_f1, group_recall, redundant_picks) for the three block types at 2%.
  5. Mechanism: per-run block/feature-level iteration counts and accepted multi-feature blocks,
     read from the FSLogger dirs ($LOGS_DIR/fs_grid/{q2,x2_blocks}/<ds>/<arm>/seed<k>).

Decision rule (pre-registered): framing A iff hierarchical vs singletons at 2% is faster with
paired Wilcoxon on log runtime p < 0.05 AND geomean speedup >= 1.3 AND mean perf delta >= -0.005;
otherwise framing B.

    uv run src/analyze_fs_x2.py --out report/fs_x2
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analyze_fs_benchmark import cd_diagram, load_runs
from config.constants import Paths

Q2_ARMS = ["csfs_quality", "csfs_balanced", "sfs_backward"]
X2_ARMS = ["csfs_quality_singletons", "csfs_balanced_singletons", "csfs_balanced_random"]
HIER2, SING2, RAND2 = "csfs_balanced", "csfs_balanced_singletons", "csfs_balanced_random"
HIER0, SING0, SFS = "csfs_quality", "csfs_quality_singletons", "sfs_backward"
PERF = "perf_lgbm_vs_all"


def pivot(df, col):
    return df.pivot_table(index="dataset", columns="config", values=col, aggfunc="mean")


def gm(x):
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def paired(perf, rt, a, b):
    """Effect of a vs b (a = blocks arm): runtime ratio a/b and perf delta a-b."""
    p = perf[[a, b]].dropna()
    r = rt[[a, b]].dropna()
    dp = p[a] - p[b]
    lr = np.log(r[a]) - np.log(r[b])
    return {
        "n": int(len(r)),
        "runtime_geomean_ratio": float(np.exp(lr.mean())),
        "speedup": float(np.exp(-lr.mean())),
        "log_runtime_wilcoxon_p": float(wilcoxon(lr).pvalue),
        "n_faster": int((lr < 0).sum()),
        "perf_mean_delta": float(dp.mean()),
        "perf_mean_abs_delta": float(dp.abs().mean()),
        "perf_wilcoxon_p": float(wilcoxon(dp).pvalue) if (dp != 0).any() else 1.0,
        "per_dataset_ratio": {k: float(v) for k, v in np.exp(lr).items()},
    }


def mechanism(logs_root: Path) -> pd.DataFrame:
    def npy(d, n):
        f = d / f"{n}.npy"
        return np.atleast_1d(np.load(f, allow_pickle=True)).tolist() if f.exists() else []

    rows = []
    for sub, arms in [("q2", [HIER0, HIER2]), ("x2_blocks", [SING0, SING2, RAND2])]:
        for arm in arms:
            for d in sorted((logs_root / sub).glob(f"*/{arm}/seed*")):
                if not (d / "validation").exists():
                    continue
                its = os.listdir(d / "validation")
                fin = pickle.load(open(d / "final_clusters.pkl", "rb")) if (d / "final_clusters.pkl").exists() else {}
                accepted = npy(d, "fast_stop_cluster_id")
                multi = [i for i in accepted if len(fin.get(i, [])) > 1]
                rows.append({
                    "dataset": d.parent.parent.name, "config": arm, "seed": d.name,
                    "iterations": len(its),
                    "feature_level_iterations": len(npy(d, "feature_level_iteration")),
                    "multi_block_accepts": len(multi),
                    "features_removed_in_blocks": sum(len(fin[i]) for i in multi),
                })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q2-dir", default="fs_benchmark_results/q2")
    ap.add_argument("--x2-dir", default="fs_benchmark_results/x2_blocks")
    ap.add_argument("--logs-root", default=str(Paths.LOGS / "fs_grid"))
    ap.add_argument("--out", default="report/fs_x2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    q2 = load_runs(Path(args.q2_dir))
    df = pd.concat([q2[q2["config"].isin(Q2_ARMS)], load_runs(Path(args.x2_dir))], ignore_index=True)
    df.to_csv(out / "x2_runs.csv", index=False)
    perf, rt = pivot(df, PERF), pivot(df, "runtime_s")
    perf.to_csv(out / "x2_pivot_performance.csv")
    rt.to_csv(out / "x2_pivot_runtime.csv")

    # 1. decomposition
    steps = [SFS, SING0, SING2, HIER2]
    dec = rt[steps].copy()
    dec["sing_m0/sfs"] = dec[SING0] / dec[SFS]
    dec["sing_2%/sing_m0"] = dec[SING2] / dec[SING0]
    dec["hier_2%/sing_2%"] = dec[HIER2] / dec[SING2]
    dec["hier_2%/sfs"] = dec[HIER2] / dec[SFS]
    dec["budget_k"] = df.groupby("dataset")["n_features"].first()
    dec.to_csv(out / "x2_speedup_decomposition.csv")
    ratio_cols = ["sing_m0/sfs", "sing_2%/sing_m0", "hier_2%/sing_2%", "hier_2%/sfs"]
    overall = {c: gm(dec[c]) for c in ratio_cols}

    # 2. factorial
    fact = {
        "blocks_at_2pct (hier vs sing)": paired(perf, rt, HIER2, SING2),
        "blocks_at_m0 (hier vs sing)": paired(perf, rt, HIER0, SING0),
        "random_vs_hier_at_2pct": paired(perf, rt, RAND2, HIER2),
        "random_vs_sing_at_2pct": paired(perf, rt, RAND2, SING2),
    }

    # 3. CD
    arms6 = [SFS, HIER2, SING2, RAND2, HIER0, SING0]
    cd = cd_diagram(perf[arms6], higher_is_better=True,
                    title="X2: perf_lgbm_vs_all, block-strategy arms", out=out / "x2_cd_performance.png")

    # 4. synthetic selection quality
    syn = df[df["dataset"].str.match(r"friedman1|linear_redundant|correlated_clusters")]
    selq = (syn[syn["config"].isin([HIER2, SING2, RAND2])]
            .groupby(["dataset", "config"])[["sel_f1", "sel_group_recall", "sel_redundant_picks"]]
            .mean().round(3))
    selq.to_csv(out / "x2_selection_quality.csv")

    # 5. mechanism
    mech = mechanism(Path(args.logs_root))
    mech.to_csv(out / "x2_mechanism_runs.csv", index=False)
    mech_sum = mech.groupby("config")[["iterations", "feature_level_iterations",
                                       "multi_block_accepts", "features_removed_in_blocks"]].sum()
    mech_ds = mech.groupby(["dataset", "config"])["multi_block_accepts"].mean().unstack()

    # decision
    b2 = fact["blocks_at_2pct (hier vs sing)"]
    crit = {
        "faster_p_lt_0.05": b2["log_runtime_wilcoxon_p"] < 0.05 and b2["speedup"] > 1,
        "geomean_speedup_ge_1.3": b2["speedup"] >= 1.3,
        "mean_perf_delta_ge_-0.005": b2["perf_mean_delta"] >= -0.005,
    }
    framing = "A" if all(crit.values()) else "B"

    res = {"n_runs": int(len(df)), "decomposition_geomean": overall, "factorial": fact,
           "cd": cd, "mechanism_totals": mech_sum.to_dict(), "decision_criteria": crit,
           "framing": framing}
    with open(out / "x2_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)

    pd.set_option("display.width", 250)
    print(f"runs={len(df)}  datasets={perf.shape[0]}")
    print("\n[1] Speedup decomposition (runtime ratios, <1 = faster)")
    print(dec[["budget_k"] + ratio_cols].round(2).sort_values("budget_k").to_string())
    print("geomean:", {k: round(v, 3) for k, v in overall.items()})
    print("\n[2] Factorial")
    for k, v in fact.items():
        print(f"  {k:30s} ratio={v['runtime_geomean_ratio']:.3f} (speedup {v['speedup']:.2f}x, faster on "
              f"{v['n_faster']}/{v['n']}) p_rt={v['log_runtime_wilcoxon_p']:.4f} | perf mean Δ={v['perf_mean_delta']:+.4f} "
              f"mean|Δ|={v['perf_mean_abs_delta']:.4f} p={v['perf_wilcoxon_p']:.3f}")
    print(f"\n[3] CD: Friedman p={cd['friedman_p']:.3g} CD={cd['cd']:.2f}")
    for m, r in sorted(cd["avg_ranks"].items(), key=lambda x: x[1]):
        print(f"      {m:26s} {r:.2f}")
    print("\n[4] Synthetic selection quality (2% arms)")
    print(selq.unstack("config").to_string())
    print("\n[5] Mechanism totals")
    print(mech_sum.to_string())
    print("mean multi-block accepts per run:")
    print(mech_ds.round(1).to_string())
    print(f"\nDecision criteria: {crit}  ->  FRAMING {framing}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
