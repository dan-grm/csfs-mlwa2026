#!/usr/bin/env python3
"""
X8 (issue 12): domain insights from the CSFS-auto selections (RE4 = csfs_balanced + early stopping,
K=1; decision D8) on all 14 assets x {forecast_available, digital_twin} x 3 seeds.
Wind forecast_available comes from the availability-filtered re-run (renewables_avail, issue 15);
everything else from the archive (renewables). The feature universe per cell is the RE1
all-features run of the same root.

  1. Selection frequency (feature x asset, over seeds) per cell, literature-set membership (X6 sets),
     kept share; headline = features NOT in the literature-typical set that CSFS-auto keeps in
     >= 80% of runs.
  2. Certified-removable features from the removal ledger: per feature, share of runs in which it
     was removed with an NI certificate and the median / max certified cost (max_cost_rel);
     the most frequent multi-feature blocks.
  4. Blade pitch (wind dt): keep rates under SFS / csfs-balanced (RE1) and CSFS-auto (RE4), plus the
     initial correlation block pitch sits in.
  5. Cross-asset stability: mean pairwise Jaccard of CSFS-auto selections within each cell.
  (3. calendar trap: dropped, D8.)

    uv run src/analyze_x8.py --out report/x8
"""

import argparse
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from analyze_renewables import build_ledger, collect  # noqa: E402
from config.constants import Paths  # noqa: E402

AUTO = "csfs-balanced-adaptive"
PITCH = "Blade Pitch Angle"
HEADLINE_KEEP = 0.8
CELLS = [("wind", "forecast_available"), ("wind", "digital_twin"), ("pv", "forecast_available"), ("pv", "digital_twin")]


def _root(dom: str, ft: str) -> str:
    return "renewables_avail" if (dom, ft) == ("wind", "forecast_available") else "renewables"


def load() -> dict:
    data = {}
    for root in ["renewables", "renewables_avail"]:
        for res in ["re1", "re4"]:
            runs, feats = collect(res=res, root=root)
            data[(root, res)] = (runs[runs.complete], feats)
    lit_runs, lit_feats = collect(res="x6", root="renewables")
    data["lit"] = lit_feats
    return data


def literature_sets(lit_feats: pd.DataFrame) -> dict:
    """{(domain, fs_type): {"minimal": set, "typical": set}} from the X6 runs (wind _fa == _dt)."""
    out = {}
    for dom, ft in CELLS:
        sc = "fa" if (dom == "wind" or ft == "forecast_available") else "dt"
        out[(dom, ft)] = {lvl: set(lit_feats[(lit_feats.domain == dom) &
                                              (lit_feats.fs_type == f"literature_{lvl}_{sc}")].feature)
                          for lvl in ["minimal", "typical"]}
    return out


def selection_frequency(data, lit) -> tuple[dict, pd.DataFrame]:
    res, freq_tables = {}, []
    for dom, ft in CELLS:
        root = _root(dom, ft)
        runs, feats = data[(root, "re4")]
        r1, f1 = data[(root, "re1")]
        runs = runs[(runs.domain == dom) & (runs.fs_type == ft)]
        feats = feats[(feats.domain == dom) & (feats.fs_type == ft)]
        universe = sorted(set(f1[(f1.domain == dom) & (f1.fs_type == ft) & (f1.method == "allfeat")].feature))
        n_runs_asset = runs.groupby("asset").size()
        by_asset = (feats.groupby(["feature", "asset"]).size().unstack(fill_value=0)
                    .reindex(index=universe, fill_value=0).div(n_runs_asset, axis=1).fillna(0))
        overall = feats.groupby("feature").size().reindex(universe, fill_value=0) / len(runs)
        tab = by_asset.assign(keep_rate=overall,
                              in_lit_typical=[f in lit[(dom, ft)]["typical"] for f in universe],
                              in_lit_minimal=[f in lit[(dom, ft)]["minimal"] for f in universe])
        tab = tab.sort_values("keep_rate", ascending=False)
        tab.insert(0, "cell", f"{dom}_{ft}")
        freq_tables.append(tab.reset_index(names="feature"))
        headline = tab[(~tab.in_lit_typical) & (tab.keep_rate >= HEADLINE_KEEP)].keep_rate
        res[f"{dom}_{ft}"] = {
            "n_runs": int(len(runs)), "n_universe": len(universe),
            "kept_share_median": float((runs.n_selected / len(universe)).median()),
            "kept_share_range": [float((runs.n_selected / len(universe)).min()),
                                 float((runs.n_selected / len(universe)).max())],
            "lit_typical_keep_rate": tab[tab.in_lit_typical].keep_rate.round(2).to_dict(),
            "headline_non_literature_kept_ge_80pct": headline.round(2).to_dict(),
            "least_kept": tab.keep_rate.sort_values().head(8).round(2).to_dict(),
        }
    return res, pd.concat(freq_tables, ignore_index=True)


def certified_removals(data) -> tuple[dict, pd.DataFrame]:
    ledgers = {root: build_ledger(res="re4", root=root) for root in ["renewables", "renewables_avail"]}
    res = {}
    rows = []
    for dom, ft in CELLS:
        root = _root(dom, ft)
        runs = data[(root, "re4")][0]
        n = int(((runs.domain == dom) & (runs.fs_type == ft)).sum())
        led = ledgers[root]
        sub = led[(led.domain == dom) & (led.fs_type == ft) & led.run_name.isin(runs.run_name)]
        long = sub.assign(feature=sub.features_removed.str.split("|")).explode("feature")
        per_f = long.groupby("feature").agg(
            n_runs_removed=("run_name", "nunique"), median_cost=("max_cost_rel", "median"),
            max_cost=("max_cost_rel", "max"), share_in_block=("n_features_removed", lambda s: float((s > 1).mean())))
        per_f["removed_share"] = per_f.n_runs_removed / n
        per_f = per_f.sort_values("removed_share", ascending=False)
        per_f.insert(0, "cell", f"{dom}_{ft}")
        rows.append(per_f.reset_index())
        blocks = sub[sub.n_features_removed > 1].features_removed.value_counts()
        res[f"{dom}_{ft}"] = {
            "n_removals": int(len(sub)), "all_passed": bool(sub.passed.all()),
            "multi_feature_blocks": int((sub.n_features_removed > 1).sum()),
            "features_in_blocks": int(sub[sub.n_features_removed > 1].n_features_removed.sum()),
            "max_cost_rel_median": float(sub.max_cost_rel.median()),
            "max_cost_rel_max": float(sub.max_cost_rel.max()),
            "removed_in_ge_half_of_runs": per_f[per_f.removed_share >= 0.5][["removed_share", "median_cost", "max_cost"]]
            .round(4).to_dict("index"),
            "top_blocks": {k: int(v) for k, v in blocks.head(5).items()},
        }
    return res, pd.concat(rows, ignore_index=True)


def pitch(data) -> dict:
    r1, f1 = data[("renewables", "re1")]
    r4, f4 = data[("renewables", "re4")]
    out = {}
    for name, runs, feats, methods in [("re1", r1, f1, ["sfs-backward", "csfs-balanced", "csfs-quality", "csfs-fast"]),
                                       ("re4", r4, f4, [AUTO])]:
        for m in methods:
            rr = runs[(runs.domain == "wind") & (runs.fs_type == "digital_twin") & (runs.method == m)]
            ff = feats[(feats.domain == "wind") & (feats.fs_type == "digital_twin") & (feats.method == m)]
            if len(rr):
                out[f"{name}_{m}_keep_rate"] = float((ff.feature == PITCH).sum() / len(rr))
    mates = []
    for run_dir in (Paths.LOGS / "renewables" / "re4").glob("wind-*_digital_twin_*"):
        f = run_dir / "initial_clusters.pkl"
        if f.exists():
            for c in pickle.load(open(f, "rb")).values():
                if PITCH in c:
                    mates.append(tuple(sorted(x for x in c if x != PITCH)))
    out["initial_block_mates"] = {"|".join(k) or "(singleton)": int(v) for k, v in pd.Series(mates).value_counts().items()}
    return out


def stability(data) -> dict:
    out = {}
    for dom, ft in CELLS:
        root = _root(dom, ft)
        feats = data[(root, "re4")][1]
        sub = feats[(feats.domain == dom) & (feats.fs_type == ft) & (feats.method == AUTO)]
        jac = []
        for _, s in sub.groupby("seed"):
            sets = [set(g.feature) for _, g in s.groupby("asset")]
            jac += [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
        out[f"{dom}_{ft}"] = {"mean_jaccard": float(np.mean(jac)), "n_pairs": len(jac)}
    return out


# Both domain heatmaps are drawn with the same physical cell size and included unscaled side by
# side in the paper (fig:re:selection_wind / _pv), so their fonts and cells match exactly.
HEATMAP_CELL_CM = 0.34
# digital-twin-only features kept in every run are merged into one summary row, but only when there
# are at least this many (wind dt: 20 turbine-state channels; pv dt has a single one, kept as a row)
COLLAPSE_MIN = 5
# Row labels come from the datasets' diagram name maps. That map gives grouped labels ("Phase Temp.
# 1-3" for the first channel, "" for the others), which a heatmap row cannot use, so those get their
# own name here; the time features keep the long form in both domains.
LABEL_OVERRIDES = {
    "Wind Speed 1": "Wind Speed 1", "Wind Speed 2": "Wind Speed 2",  # as in the text
    "Generator Bearing Temperature": "Gen. Bearing Temp. 1",
    "Generator Bearing 2 Temperature": "Gen. Bearing Temp. 2",
    **{f"Generator Phase {i} Temperature": f"Gen. Phase {i} Temp." for i in (1, 2, 3)},
    **{f"High Voltage Transformer Phase {i} Temperature": f"HV Transf. {i} Temp." for i in (1, 2, 3)},
    **{f"Grid Rotor Inverter Phase {i} Temperature": f"Rotor Inv. {i} Temp." for i in (1, 2, 3)},
    "DayOfYear": "Day of Year", "MinuteOfDay": "Minute of Day",
}


def short_labels(dom: str, features: list[str]) -> list[str]:
    """Abbreviated row labels (diagram name map of the dataset, LABEL_OVERRIDES first)."""
    from data.dataset import SolarDataset, WindDataset

    diagram = (WindDataset if dom == "wind" else SolarDataset).get_diagram_feature_name_map(None)
    labels = [LABEL_OVERRIDES.get(f) or diagram.get(f) or f for f in features]
    dup = pd.Series(labels)[pd.Series(labels).duplicated()].tolist()
    if dup:
        raise ValueError(f"{dom}: abbreviated heatmap labels are not unique: {dup}")
    return labels


def heatmap_rows(freq: pd.DataFrame, dom: str) -> tuple[list[str], list[str], list[str]]:
    """Row order for the merged wd|dt heatmap of one domain: (features shared by both scenarios,
    sorted by wd then dt keep rate; dt-only features shown individually, sorted by dt keep rate;
    dt-only features kept in every run, merged into one summary row, or [] if fewer than COLLAPSE_MIN)."""
    wd = freq[freq.cell == f"{dom}_forecast_available"].set_index("feature")
    dt = freq[freq.cell == f"{dom}_digital_twin"].set_index("feature")
    if not set(wd.index) <= set(dt.index):
        raise ValueError(f"{dom}: weather-driven features are not a subset of the digital-twin ones")
    shared = list(dt.loc[wd.index].assign(wd_rate=wd.keep_rate)
                  .sort_values(["wd_rate", "keep_rate"], ascending=False, kind="stable").index)
    dt_only = dt.drop(index=wd.index).sort_values("keep_rate", ascending=False, kind="stable")
    always = sorted(dt_only.index[dt_only.keep_rate == 1])
    if len(always) < COLLAPSE_MIN:
        always = []
    return shared, [f for f in dt_only.index if f not in always], always


def heatmaps(freq: pd.DataFrame, out: Path) -> None:
    """One heatmap per domain: feature x asset keep rate under CSFS-auto, weather-driven and
    digital-twin column groups side by side on a shared feature axis (each group ending with the
    keep rate over all assets). wd features are a subset of dt features, so wd cells of dt-only
    features stay blank. Features literature-typical in either scenario are marked with a dagger;
    dt-only features kept in every run are merged into one summary row (see heatmap_rows). Every
    panel uses the same cell size (HEATMAP_CELL_CM); the shared colour bar sits in the empty
    weather-driven block of the pv panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    import data.dataset  # noqa: F401  (imported for short_labels; its import changes rcParams, so before use_style)
    from paper_style import CM, CSFS_RAMP, MUTED, save, use_style

    use_style()
    # CSFS-auto keep rates: the CSFS blue ramp (0 = light grey, so "never kept" differs from "not available")
    cmap = LinearSegmentedColormap.from_list("csfs_ramp", CSFS_RAMP)
    cmap.set_bad("white")  # feature not available in this scenario
    meta = {"cell", "keep_rate", "in_lit_typical", "in_lit_minimal"}
    cell = HEATMAP_CELL_CM * CM
    for dom in ["wind", "pv"]:
        groups = []
        for ft in ["forecast_available", "digital_twin"]:
            tab = freq[freq.cell == f"{dom}_{ft}"].set_index("feature")
            assets = [c for c in tab.columns if c not in meta and tab[c].notna().any()]
            groups.append((tab, assets))
        shared, dt_rows, always = heatmap_rows(freq, dom)
        rows = shared + dt_rows
        (wd, aw), (dt, ad) = groups
        mw = wd.reindex(rows)[aw + ["keep_rate"]].to_numpy(float)
        md = dt.reindex(rows)[ad + ["keep_rate"]].to_numpy(float)
        # literature-typical in either scenario (pv: NWP variables in wd, measured LMD variables in dt)
        lit = set(wd.index[wd.in_lit_typical]) | set(dt.index[dt.in_lit_typical])
        labels = [f"{lab} \u2020" if f in lit else lab for f, lab in zip(rows, short_labels(dom, rows))]
        if always:
            mw = np.vstack([mw, np.full((1, mw.shape[1]), np.nan)])
            md = np.vstack([md, np.ones((1, md.shape[1]))])
            labels.append(f"{len(always)} turbine features" if dom == "wind" else f"{len(always)} further features")
        nw = mw.shape[1]
        mat = np.column_stack([mw, np.full((mw.shape[0], 1), np.nan), md])
        n_rows, n_cols = mat.shape

        # axes of fixed physical size inside a generous canvas; savefig crops to the content
        aw_in, ah_in = n_cols * cell, n_rows * cell
        fw, fh = aw_in + 3.0, ah_in + 2.0
        fig = plt.figure(figsize=(fw, fh))
        ax = fig.add_axes([2.5 / fw, 1.2 / fh, aw_in / fw, ah_in / fh])
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=1, aspect="auto",
                       extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5))
        dt0 = nw + 1  # first digital-twin column
        ax.set_xticks(list(range(nw)) + list(range(dt0, n_cols)), aw + ["all"] + ad + ["all"], rotation=90)
        ax.set_yticks(range(n_rows), labels, fontsize=7.5)
        if always:
            ax.get_yticklabels()[-1].set_fontstyle("italic")
            ax.axhline(len(rows) - 0.5, color="white", linewidth=3)
        ax.set_xticks([x - 0.5 for x in range(n_cols + 1)], minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
        ax.set_xlim(-0.5, n_cols - 0.5)
        # blank column between the scenarios
        ax.axvspan(nw - 0.5, nw + 0.5, color="white", zorder=2)
        # "all" columns set off from the per-asset columns
        ax.vlines(nw - 1.5, -0.5, len(shared) - 0.5, color=MUTED, linewidth=0.8, zorder=3)
        ax.vlines(n_cols - 1.5, -0.5, n_rows - 0.5, color=MUTED, linewidth=0.8, zorder=3)
        ax.hlines(len(shared) - 0.5, -0.5, n_cols - 0.5, color=MUTED, linewidth=0.6, linestyles=":", zorder=3)
        for x, name in [((nw - 1) / 2, "weather-\ndriven"), ((dt0 + n_cols - 1) / 2, "digital\ntwin")]:
            ax.text(x, -0.8, name, ha="center", va="bottom", fontsize=8, linespacing=1.0)
        ax.set_xlabel("turbine" if dom == "wind" else "station")
        for sp in ax.spines.values():
            sp.set_visible(False)
        if dom == "pv":  # one colour bar for both panels, in the empty weather-driven block
            y_mid = (len(shared) + n_rows) / 2
            cax = ax.inset_axes([1 / n_cols, 1 - (y_mid + 0.6) / n_rows, (nw - 2) / n_cols, 0.6 / n_rows])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
            cb.ax.set_xticklabels(["0", "", "0.5", "", "1"])
            cb.ax.set_title("keep rate (share of seeds)", fontsize=7.5, pad=3)
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, labelsize=7)
        save(fig, out / f"x8_selection_freq_{dom}.png")
        if always:
            print(f"[x8] {dom}: merged {len(always)} always-kept digital-twin features: {', '.join(always)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report/x8")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load()
    lit = literature_sets(data["lit"])
    res = {"literature_sets": {f"{d}_{t}": {k: sorted(v) for k, v in s.items()} for (d, t), s in lit.items()}}
    res["1_selection"], freq = selection_frequency(data, lit)
    freq.to_csv(out / "x8_selection_frequency.csv", index=False)
    heatmaps(freq, out)
    res["2_certified"], per_f = certified_removals(data)
    per_f.to_csv(out / "x8_certified_removals.csv", index=False)
    res["4_pitch"] = pitch(data)
    res["5_stability"] = stability(data)
    with open(out / "x8_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "literature_sets"}, indent=1, default=float))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
