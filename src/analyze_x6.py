#!/usr/bin/env python3
"""
X6 (issue 10): value of the full feature set vs literature-standard feature sets.

Per domain x scenario cell, RMSE ladder lit_minimal -> lit_typical -> all-features -> CSFS-auto,
paired over (asset, seed), using ``rmse_median`` (median over bootstrap test resamples):

  cell        lit sets (x6)                 all-features              CSFS-auto (RE4 args, K=1, D8)
  wind fa     x6 (filtered)                 renewables_avail/re1      renewables_avail/re4
  wind dt*    x6 wind _fa sets (filtered)   x6_dt_avail, available    x6_dt_avail, available rows
  pv fa       x6 lit_*_fa                   renewables/re1            renewables/re4
  pv dt       x6 lit_*_dt                   renewables/re1            renewables/re4

* wind dt on the available rows: the dt models are scored on the non-stopped test rows, which are
  exactly the rows kept by the fa availability filter (same split, same mask), so the cell compares
  on identical rows. Wind literature sets are weather-only, so _fa == _dt (issue 02).
  The dt "all rows" numbers (the digital-twin task) are reported alongside.

Pre-registered expectations (issue 10; matrices committed in 9021fe0):
  wind fa: all-features beats lit_typical by ~5-20% RMSE; lit_minimal clearly worst.
  wind dt (available rows): dt ~ fa-all (within ~10%).
  pv fa: all-features beats lit_typical by ~5-15%;  pv dt: ~3-10%.
  CSFS-auto ~ all-features in every cell.
Decision: full set significantly better than lit_typical in >= 3 of 4 cells -> abstract claim.

    uv run src/analyze_x6.py --out report/x6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from analyze_renewables import collect  # noqa: E402

KEY = ["asset", "seed"]
LADDER = ["lit_minimal", "lit_typical", "all_features", "csfs_auto"]


def _runs(root: str, res: str) -> pd.DataFrame:
    df, _ = collect(res=res, root=root)
    return df[df.complete].copy()


def _wil(d: pd.Series) -> dict:
    d = d.dropna()
    p = float(wilcoxon(d).pvalue) if len(d) >= 2 and (d != 0).any() else 1.0
    return {"n": int(len(d)), "median": float(d.median()), "mean": float(d.mean()),
            "n_negative": int((d < 0).sum()), "wilcoxon_p": p}


def build_cells(x6, dt_av, re1, re4, re1_av, re4_av) -> pd.DataFrame:
    """Long table: cell, asset, seed, arm, rmse, r2 (+ n_selected)."""
    rows = []

    def add(cell, frame, arm, rmse_col="rmse_median", r2_col="r2_median"):
        for _, r in frame.iterrows():
            rows.append({"cell": cell, "asset": r.asset, "seed": r.seed, "arm": arm,
                         "rmse": r[rmse_col], "r2": r[r2_col], "n_selected": r.n_selected})

    for dom in ["wind", "pv"]:
        for sc in ["fa", "dt"]:
            cell = f"{dom}_{sc}"
            lit_sc = "fa" if dom == "wind" else sc
            for lvl in ["minimal", "typical"]:
                add(cell, x6[(x6.domain == dom) & (x6.fs_type == f"literature_{lvl}_{lit_sc}")], f"lit_{lvl}")
            if dom == "wind" and sc == "fa":
                add(cell, re1_av[(re1_av.domain == "wind") & (re1_av.method == "allfeat")], "all_features")
                add(cell, re4_av[re4_av.domain == "wind"], "csfs_auto")
            elif dom == "wind" and sc == "dt":
                add(cell, dt_av[dt_av.method == "allfeat"], "all_features", "available_rmse_median", "available_r2_median")
                add(cell, dt_av[dt_av.method == "csfs-balanced-adaptive"], "csfs_auto",
                    "available_rmse_median", "available_r2_median")
                # the digital-twin task itself (all test rows) and the filtered fa all-features on the same rows
                add("wind_dt_allrows", dt_av[dt_av.method == "allfeat"], "all_features")
                add("wind_dt_allrows", dt_av[dt_av.method == "csfs-balanced-adaptive"], "csfs_auto")
                add(cell, re1_av[(re1_av.domain == "wind") & (re1_av.method == "allfeat")], "fa_all_features")
            else:
                ft = "forecast_available" if sc == "fa" else "digital_twin"
                add(cell, re1[(re1.domain == dom) & (re1.fs_type == ft) & (re1.method == "allfeat")], "all_features")
                add(cell, re4[(re4.domain == dom) & (re4.fs_type == ft)], "csfs_auto")
    return pd.DataFrame(rows)


def analyse(long: pd.DataFrame) -> dict:
    res = {}
    for cell, g in long.groupby("cell"):
        rm = g.pivot_table(index=KEY, columns="arm", values="rmse")
        r2 = g.pivot_table(index=KEY, columns="arm", values="r2")
        out = {"n": int(len(rm)),
               "rmse_mean": rm.mean().round(3).to_dict(), "r2_mean": r2.mean().round(4).to_dict(),
               "n_selected_median": g.groupby("arm").n_selected.median().to_dict()}
        if "lit_typical" in rm:
            for arm in ["lit_minimal", "all_features", "csfs_auto"]:
                if arm in rm:
                    out[f"{arm}_vs_lit_typical"] = _wil(rm[arm] / rm["lit_typical"] - 1)
            if "all_features" in rm:
                per_asset = (rm["all_features"] / rm["lit_typical"] - 1).groupby("asset").mean()
                out["all_vs_typical_per_asset"] = per_asset.round(4).to_dict()
                out["assets_all_better"] = f"{int((per_asset < 0).sum())}/{len(per_asset)}"
        if {"csfs_auto", "all_features"} <= set(rm):
            out["csfs_auto_vs_all_features"] = _wil(rm["csfs_auto"] / rm["all_features"] - 1)
        if {"all_features", "fa_all_features"} <= set(rm):
            out["dt_all_vs_fa_all_available_rows"] = _wil(rm["all_features"] / rm["fa_all_features"] - 1)
        res[cell] = out
    main = ["wind_fa", "wind_dt", "pv_fa", "pv_dt"]
    sig = {c: bool(res[c]["all_features_vs_lit_typical"]["wilcoxon_p"] < 0.05
                   and res[c]["all_features_vs_lit_typical"]["median"] < 0) for c in main}
    res["decision"] = {"all_sig_better_by_cell": sig, "n_cells": int(sum(sig.values())),
                       "abstract_claim": bool(sum(sig.values()) >= 3)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report/x6")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    x6, dt_av = _runs("renewables", "x6"), _runs("renewables", "x6_dt_avail")
    re1, re4 = _runs("renewables", "re1"), _runs("renewables", "re4")
    re1_av, re4_av = _runs("renewables_avail", "re1"), _runs("renewables_avail", "re4")
    long = build_cells(x6, dt_av, re1, re4, re1_av, re4_av)
    long.to_csv(out / "x6_long.csv", index=False)
    res = analyse(long)
    res["n_runs"] = {"x6": int(len(x6)), "x6_dt_avail": int(len(dt_av))}
    # sanity: the dt-avail all-features runs on all rows should reproduce archived RE1 wind dt all-features
    a = dt_av[dt_av.method == "allfeat"].set_index(KEY)["rmse_median"]
    b = re1[(re1.domain == "wind") & (re1.fs_type == "digital_twin") & (re1.method == "allfeat")].set_index(KEY)["rmse_median"]
    res["sanity_dt_allfeat_vs_re1_max_abs_rel"] = float((a / b.reindex(a.index) - 1).abs().max())
    with open(out / "x6_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)

    fmt = lambda v: f"median {v['median']:+.1%} mean {v['mean']:+.1%} better {v['n_negative']}/{v['n']} p={v['wilcoxon_p']:.3g}"  # noqa: E731
    print(f"runs: {res['n_runs']}  sanity dt all-features vs RE1 (max |rel|): {res['sanity_dt_allfeat_vs_re1_max_abs_rel']:.4f}")
    for cell in ["wind_fa", "wind_dt", "wind_dt_allrows", "pv_fa", "pv_dt"]:
        r = res[cell]
        print(f"\n[{cell}] n={r['n']}  RMSE {r['rmse_mean']}  R2 {r['r2_mean']}  n_sel {r['n_selected_median']}")
        for k in ["lit_minimal_vs_lit_typical", "all_features_vs_lit_typical", "csfs_auto_vs_lit_typical",
                  "csfs_auto_vs_all_features", "dt_all_vs_fa_all_available_rows"]:
            if k in r:
                print(f"   {k:34s} {fmt(r[k])}")
        if "all_vs_typical_per_asset" in r:
            print(f"   all-features better on assets {r['assets_all_better']}: {r['all_vs_typical_per_asset']}")
    print(f"\nDecision: {res['decision']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
