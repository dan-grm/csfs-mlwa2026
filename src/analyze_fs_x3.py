#!/usr/bin/env python3
"""
Pre-registered analysis of the X3 anchor ablation (issue 07): ni-anchor original vs best.

Arms (identical except the anchor; budget-fixed, 2% relative margin, hierarchical g3):
  fs_benchmark_results/x3_anchor:  csfs_balanced_anchor_original
  fs_benchmark_results/q2:         csfs_balanced (anchor best)
  fs_benchmark_results/q3_anchor:  csfs_balanced_moving, csfs_balanced_best (5 datasets; secondary)

Pre-registered expectations (fs_grid_x3_anchor.yaml, commit 0497184):
  - original and best coincide whenever no accepted removal improves on the full set -> perf tie
    overall (paired two-sided Wilcoxon on perf_lgbm_vs_all over datasets, p > 0.05), runtime ratio ~1.
  - Where removing noise improves validation (synthetic sets, maybe eye_movements), best is stricter:
    slightly slower, test perf >= original.
  - Both bound cumulative drift (unlike moving).
Decision: tie -> one sentence + appendix table; original significantly better -> limitation, no change.

Unit of analysis: dataset (seed-averaged). Also: per-run identical-selection rate (same selected
feature set under both anchors, same dataset/seed).

    uv run src/analyze_fs_x3.py --out report/fs_x3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analyze_fs_benchmark import load_runs

ORIG, BEST = "csfs_balanced_anchor_original", "csfs_balanced"
PERF = "perf_lgbm_vs_all"
SYN = r"friedman1|linear_redundant|correlated_clusters"


def pivot(df, col):
    return df.pivot_table(index="dataset", columns="config", values=col, aggfunc="mean")


def paired(perf, rt, a, b):
    p, r = perf[[a, b]].dropna(), rt[[a, b]].dropna()
    dp = p[a] - p[b]
    lr = np.log(r[a]) - np.log(r[b])
    return {
        "n": int(len(p)),
        "perf_mean_delta": float(dp.mean()), "perf_median_delta": float(dp.median()),
        "perf_mean_abs_delta": float(dp.abs().mean()),
        "perf_n_a_better": int((dp > 0).sum()), "perf_n_equal": int((dp == 0).sum()),
        "perf_wilcoxon_p": float(wilcoxon(dp).pvalue) if (dp != 0).sum() >= 2 else 1.0,
        "runtime_geomean_ratio": float(np.exp(lr.mean())),
        "log_runtime_wilcoxon_p": float(wilcoxon(lr).pvalue),
        "per_dataset_perf_delta": dp.round(4).to_dict(),
        "per_dataset_runtime_ratio": np.exp(lr).round(3).to_dict(),
    }


def selections(root: Path, config: str) -> dict:
    out = {}
    for f in root.glob(f"*/{config}/seed*.json"):
        with open(f) as fh:
            out[(f.parent.parent.name, f.stem)] = frozenset(json.load(fh)["selected_features"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x3-dir", default="fs_benchmark_results/x3_anchor")
    ap.add_argument("--q2-dir", default="fs_benchmark_results/q2")
    ap.add_argument("--q3-dir", default="fs_benchmark_results/q3_anchor")
    ap.add_argument("--out", default="report/fs_x3")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    q2 = load_runs(Path(args.q2_dir))
    df = pd.concat([load_runs(Path(args.x3_dir)), q2[q2.config == BEST]], ignore_index=True)
    df.to_csv(out / "x3_runs.csv", index=False)
    perf, rt = pivot(df, PERF), pivot(df, "runtime_s")

    res = {"n_runs": int(len(df)), "original_vs_best": paired(perf, rt, ORIG, BEST)}

    # identical selections per (dataset, seed)
    so, sb = selections(Path(args.x3_dir), ORIG), selections(Path(args.q2_dir), BEST)
    keys = sorted(set(so) & set(sb))
    same = pd.Series({k: so[k] == sb[k] for k in keys})
    same.index = pd.MultiIndex.from_tuples(same.index, names=["dataset", "seed"])
    by_ds = same.groupby("dataset").mean()
    res["identical_selection"] = {"n_runs": int(len(same)), "share": float(same.mean()),
                                  "per_dataset": by_ds.round(2).to_dict()}

    # synthetic selection quality
    syn = df[df.dataset.str.match(SYN)]
    selq = syn.groupby(["dataset", "config"])[["sel_f1", "sel_group_recall", "sel_redundant_picks"]].mean().round(3)
    selq.to_csv(out / "x3_selection_quality.csv")
    res["selection_quality"] = {f"{d}|{c}": v for (d, c), v in selq.to_dict("index").items()}

    # secondary: moving vs best vs original on the Q3 datasets
    q3 = load_runs(Path(args.q3_dir))
    q3.to_csv(out / "q3_runs.csv", index=False)  # moving/best anchor runs (5 datasets), per seed
    q3p = pivot(q3, PERF).join(perf[[ORIG, BEST]], how="inner")
    q3r = pivot(q3, "runtime_s").join(rt[[ORIG, BEST]], how="inner")
    res["q3_datasets"] = {"perf": q3p.round(4).to_dict(), "runtime_s": q3r.round(1).to_dict()}

    ob = res["original_vs_best"]
    res["tie"] = bool(ob["perf_wilcoxon_p"] > 0.05)
    res["original_significantly_better"] = bool(ob["perf_wilcoxon_p"] <= 0.05 and ob["perf_mean_delta"] > 0)
    with open(out / "x3_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)

    pd.set_option("display.width", 220)
    print(f"runs={len(df)} datasets={perf[[ORIG, BEST]].dropna().shape[0]}")
    print(f"\noriginal vs best: perf mean Δ={ob['perf_mean_delta']:+.4f} median Δ={ob['perf_median_delta']:+.4f} "
          f"mean|Δ|={ob['perf_mean_abs_delta']:.4f} original better {ob['perf_n_a_better']}/{ob['n']} "
          f"(equal {ob['perf_n_equal']}) p={ob['perf_wilcoxon_p']:.3f} | runtime ratio orig/best "
          f"{ob['runtime_geomean_ratio']:.3f} p={ob['log_runtime_wilcoxon_p']:.3f}")
    tab = pd.DataFrame({"perf_delta(orig-best)": ob["per_dataset_perf_delta"],
                        "runtime_ratio(orig/best)": ob["per_dataset_runtime_ratio"],
                        "identical_selection": res["identical_selection"]["per_dataset"]})
    print(tab.sort_values("perf_delta(orig-best)").to_string())
    print(f"\nidentical selections: {res['identical_selection']['share']:.0%} of {res['identical_selection']['n_runs']} runs")
    print("\nsynthetic selection quality:")
    print(selq.unstack("config").to_string())
    print("\nQ3 datasets (perf_lgbm_vs_all):")
    print(q3p.round(4).to_string())
    print("runtime_s:")
    print(q3r.round(1).to_string())
    print(f"\ntie={res['tie']} original_significantly_better={res['original_significantly_better']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
