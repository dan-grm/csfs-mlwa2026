#!/usr/bin/env python3
"""
X1 (issue 05): how many and which input features do published wind-turbine power-curve (WTPC) and
PV power models use, compared with the channels available in our data (EDP wind, PVOD PV)?

Inputs: $LITERATURE_STUDY_DIR/literature_review_{wt,pv}.csv.

Coding rules (state in the paper):
- Wind: only papers passing the inclusion criteria (no survey, experiments + results for WTPC,
  full text available) - 98 papers (literature review as of November 2026; 90 before). Wind speed was coded as implicit and only recorded when it was
  the sole input ("Wind Speed Only"), so features per paper = 1 + listed non-wind-speed features.
- PV: all papers with a "Used Features" entry. "PV Power" is the lagged target (autoregressive
  input), not an exogenous feature; counts are given without it (primary) and with it.
- Features are de-duplicated per paper.

Outputs (report/x1/):
  1. x1_features_per_paper.png / .csv - distribution of features per paper, wind and PV.
  2. x1_top_features.png / .csv       - top-15 features per domain (share of papers).
  3. x1_coverage.csv                  - every available channel (union of fa and dt after the base
     pipeline's drops) mapped to the literature vocabulary, with the share of papers using it;
     summary = share of channels used by no paper / by < 10% of papers.

    uv run src/analyze_x1.py --out report/x1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config.constants import Paths  # noqa: E402

# Available channels (RE1 all-features runs: union of forecast_available and digital_twin)
WIND_CHANNELS = [
    "Ambient Wind Speed", "Wind Speed 1", "Wind Speed 2", "Absolute Wind Direction", "Relative Wind Direction",
    "Nacelle Direction", "Ambient Temperature", "Ambient Temperature 2", "Atmospheric Pressure", "Humidity",
    "Precipitation", "Turbulence Intensity", "Turbulence Intensity 1", "Turbulence Intensity 2", "Wind Shear",
    "DayOfYear", "MinuteOfDay", "Blade Pitch Angle", "Rotor RPM", "Generator RPM", "Grid Frequency",
    "Pressure Sensor Frequency",
    "Generator Bearing Temperature", "Generator Bearing 2 Temperature", "Generator Phase 1 Temperature",
    "Generator Phase 2 Temperature", "Generator Phase 3 Temperature", "Generator Slip Ring Temperature",
    "Hydraulic Oil Temperature", "Gear Oil Temperature", "Gear Bearing Temperature", "Nacelle Temperature",
    "High Voltage Transformer Phase 1 Temperature", "High Voltage Transformer Phase 2 Temperature",
    "High Voltage Transformer Phase 3 Temperature", "Grid Inverter Phase 1 Temperature",
    "Grid Rotor Inverter Phase 1 Temperature", "Grid Rotor Inverter Phase 2 Temperature",
    "Grid Rotor Inverter Phase 3 Temperature", "Grid Busbar Temperature", "Control Cabinet Top Temperature",
    "Control Hub Temperature", "Spinner Temperature", "VCP Temperature", "VCP Choke Coil Temperature",
    "VCP Water Temperature",
]
# channel -> literature category (None = no matching category in any paper)
WIND_MAP = {
    "Ambient Wind Speed": "Wind Speed", "Wind Speed 1": "Wind Speed", "Wind Speed 2": "Wind Speed",
    "Absolute Wind Direction": "Wind Direction", "Relative Wind Direction": "Yaw Misalignment",
    "Nacelle Direction": "Nacelle Orientation",
    "Ambient Temperature": "Ambient Temperature", "Ambient Temperature 2": "Ambient Temperature",
    "Atmospheric Pressure": "Air Pressure", "Humidity": "Humidity", "Precipitation": None,
    "Turbulence Intensity": "Turbulence Intensity", "Turbulence Intensity 1": "Turbulence Intensity",
    "Turbulence Intensity 2": "Turbulence Intensity", "Wind Shear": "Wind Shear",
    "DayOfYear": "Datetime", "MinuteOfDay": "Datetime", "Blade Pitch Angle": "Blade Pitch Angle",
    "Rotor RPM": "Rotor RPM", "Generator RPM": "Generator speed", "Grid Frequency": None,
    "Pressure Sensor Frequency": None,
}
WIND_ALIASES = {"yaw angle": "Nacelle Orientation"}  # both = nacelle yaw position

PV_CHANNELS_BASE = ["Global Irradiance", "Temperature", "Humidity", "Wind Speed", "Wind Direction", "Pressure"]
PV_CHANNELS = (
    [f"NWP {c}" for c in PV_CHANNELS_BASE] + ["NWP Direct Irradiance"]
    + [f"LMD {c}" for c in ["Global Irradiance", "Diffuse Irradiance", "Temperature", "Pressure",
                            "Wind Direction", "Wind Speed"]]
    + ["DayOfYear", "MinuteOfDay"]
    + [f"{src} {c}" for src in ["NWP", "LMD"] for c in
       ["Apparent Zenith", "Zenith", "Apparent Elevation", "Elevation", "Azimuth", "Equation of Time",
        "GHI", "DNI", "DHI", "Relative Airmass", "Absolute Airmass"]]
)
PV_CAT = {
    "Global Irradiance": ("Global irradiance", {"Solar Irrad.", "GHI"}),
    "Direct Irradiance": ("Direct irradiance", {"DNI"}),
    "Diffuse Irradiance": ("Diffuse irradiance", {"DHI"}),
    "Temperature": ("Ambient temperature", {"Amb. Temp."}),
    "Humidity": ("Humidity", {"Humidity"}),
    "Wind Speed": ("Wind speed", {"Wind Speed"}),
    "Wind Direction": ("Wind direction", {"Wind Dir."}),
    "Pressure": ("Air pressure", {"Air Pressure"}),
    "Apparent Zenith": ("Sun zenith/elevation", {"Zenith"}), "Zenith": ("Sun zenith/elevation", {"Zenith"}),
    "Apparent Elevation": ("Sun zenith/elevation", {"Zenith"}), "Elevation": ("Sun zenith/elevation", {"Zenith"}),
    "GHI": ("Clear-sky irradiance", {"ClearSky Radiation"}), "DNI": ("Clear-sky irradiance", {"ClearSky Radiation"}),
    "DHI": ("Clear-sky irradiance", {"ClearSky Radiation"}),
    "Azimuth": ("Sun azimuth", set()), "Equation of Time": ("Equation of time", set()),
    "Relative Airmass": ("Airmass", set()), "Absolute Airmass": ("Airmass", set()),
}


def load_wind(lit_dir: Path) -> pd.DataFrame:
    w = pd.read_csv(lit_dir / "literature_review_wt.csv")
    inc = w["No Survey / Literature Review"] & w["Contains Experiments and Results for WTPC"] & w["Full Text Available"]
    w = w[inc].reset_index(drop=True)
    feats = []
    for s in w["Used Features"]:
        listed = {WIND_ALIASES.get(x.strip(), x.strip()) for x in s.split(",")} - {"Wind Speed Only", "Wind Speed"}
        feats.append(sorted(listed | {"Wind Speed"}))
    return pd.DataFrame({"paper": range(len(w)), "features": feats})


def load_pv(lit_dir: Path) -> pd.DataFrame:
    p = pd.read_csv(lit_dir / "literature_review_pv.csv").dropna(subset=["Used Features"]).reset_index(drop=True)
    feats = [sorted({x.strip() for x in s.split(",")}) for s in p["Used Features"]]
    return pd.DataFrame({"paper": range(len(p)), "features": feats})


def counts_summary(n: pd.Series) -> dict:
    return {"n_papers": int(len(n)), "median": float(n.median()), "mean": float(n.mean()),
            "share_le_3": float((n <= 3).mean()), "share_le_5": float((n <= 5).mean()),
            "n_le_5": int((n <= 5).sum()), "max": int(n.max()), "distribution": n.value_counts().sort_index().to_dict()}


def coverage(wind: pd.DataFrame, pv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    nw = len(wind)
    wuse = wind.explode("features").groupby("features").paper.nunique()
    for ch in WIND_CHANNELS:
        cat = WIND_MAP.get(ch, "Component Temperature(s)" if ch.endswith("Temperature") else None)
        n = int(wuse.get(cat, 0)) if cat else 0
        rows.append({"domain": "wind", "channel": ch, "literature_category": cat or "-", "n_papers": n,
                     "share_papers": n / nw})
    npv = len(pv)
    for ch in PV_CHANNELS:
        src, base = (ch.split(" ", 1) if ch.split(" ", 1)[0] in {"NWP", "LMD"} else ("", ch))
        if base in {"DayOfYear", "MinuteOfDay"}:
            cat, terms = "Datetime", {"Datetime"}
        else:
            cat, terms = PV_CAT[base]
        n = int(pv.features.apply(lambda fs: bool(terms & set(fs))).sum()) if terms else 0
        rows.append({"domain": "pv", "channel": ch, "literature_category": cat if terms else f"{cat} (-)",
                     "n_papers": n, "share_papers": n / npv})
    return pd.DataFrame(rows)


# display names for the literature vocabulary (figure only; CSV/JSON keep the coded names)
FEATURE_DISPLAY = {"Amb. Temp.": "Ambient temperature", "Solar Irrad.": "Solar irradiance",
                   "Wind Dir.": "Wind direction", "ClearSky Radiation": "Clear-sky radiation",
                   "Generator speed": "Generator speed", "wind veer": "Wind veer", "Cloud": "Cloud cover",
                   "PV Power": "PV power (lagged)"}


def _display(f: str) -> str:
    """Sentence case, keeping acronyms (RPM, GHI, ...)."""
    words = FEATURE_DISPLAY.get(f, f).split(" ")
    words = [w if i == 0 or not w[1:].islower() else w.lower() for i, w in enumerate(words)]
    return words[0][0].upper() + " ".join(words)[1:]


def plots(wind_n: pd.Series, pv_n: pd.Series, top: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from paper_style import FULL_W, INK, MUTED, NEUTRAL, save, style_axes, use_style

    use_style()
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 0.3 * FULL_W), sharey=False)
    for i, (ax, (name, n)) in enumerate(zip(axs, [("wind turbine power curve (n = %d papers)" % len(wind_n), wind_n),
                                                  ("PV power (n = %d papers)" % len(pv_n), pv_n)])):
        vc = n.value_counts().sort_index()
        ax.bar(vc.index, vc.values, width=0.7, color=NEUTRAL)
        ax.axvline(5.5, color=MUTED, linewidth=0.7, linestyle="--")
        ax.text(5.7, vc.max() * 0.97, f"≤ 5 features: {(n <= 5).sum()}/{len(n)} ({(n <= 5).mean():.0%})",
                color=INK, va="top")
        ax.set_title(f"({chr(97 + i)}) {name}", color=INK)
        ax.set_xlabel("input features per paper")
        ax.set_xticks(range(int(n.min()), int(n.max()) + 1, 2 if n.max() > 10 else 1))
        style_axes(ax)
    axs[0].set_ylabel("papers")
    fig.tight_layout()
    save(fig, out / "x1_features_per_paper.png")

    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 0.4 * FULL_W))
    for i, (ax, (name, t)) in enumerate(zip(axs, top.items())):
        t = t.iloc[::-1]
        ax.barh([_display(f) for f in t.index], t.values, height=0.65, color=NEUTRAL)
        for y, v in enumerate(t.values):
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("share of papers")
        ax.set_title(f"({chr(97 + i)}) {name[0].lower() + name[1:] if name.startswith('Wind') else name}", color=INK)
        ax.tick_params(axis="y", length=0)
        style_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, out / "x1_top_features.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report/x1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    wind, pv = load_wind(Paths.LITERATURE_STUDY), load_pv(Paths.LITERATURE_STUDY)
    wind_n = wind.features.apply(len)
    pv_n = pv.features.apply(lambda fs: len(set(fs) - {"PV Power"}))
    pv_n_with_power = pv.features.apply(len)
    pd.DataFrame({"domain": ["wind"] * len(wind) + ["pv"] * len(pv),
                  "n_features": list(wind_n) + list(pv_n),
                  "n_features_incl_lagged_power": list(wind_n) + list(pv_n_with_power)}
                 ).to_csv(out / "x1_features_per_paper.csv", index=False)

    top = {}
    for name, df, excl in [("Wind turbine power curve", wind, set()), ("PV power", pv, {"PV Power"})]:
        share = df.explode("features").groupby("features").paper.nunique().drop(list(excl), errors="ignore") / len(df)
        top[name] = share.sort_values(ascending=False).head(15)
    pd.concat(top, names=["domain", "feature"]).rename("share_papers").to_csv(out / "x1_top_features.csv")

    cov = coverage(wind, pv)
    cov.to_csv(out / "x1_coverage.csv", index=False)
    cov_sum = {}
    for dom, g in cov.groupby("domain"):
        cov_sum[dom] = {"n_channels": int(len(g)), "never_used": int((g.n_papers == 0).sum()),
                        "share_never_used": float((g.n_papers == 0).mean()),
                        "used_by_lt_10pct": int((g.share_papers < 0.10).sum()),
                        "share_used_by_lt_10pct": float((g.share_papers < 0.10).mean()),
                        "used_by_ge_10pct": sorted(g[g.share_papers >= 0.10].channel)}
    res = {"wind": counts_summary(wind_n), "pv_excl_lagged_power": counts_summary(pv_n),
           "pv_incl_lagged_power": counts_summary(pv_n_with_power),
           "pv_share_using_lagged_power": float(pv.features.apply(lambda fs: "PV Power" in fs).mean()),
           "wind_speed_only_share": float((wind_n == 1).mean()),
           "top_features": {k: v.round(3).to_dict() for k, v in top.items()}, "coverage": cov_sum}
    with open(out / "x1_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    plots(wind_n, pv_n, top, out)

    for k in ["wind", "pv_excl_lagged_power", "pv_incl_lagged_power"]:
        r = res[k]
        print(f"{k:22s} n={r['n_papers']} median={r['median']:.0f} mean={r['mean']:.1f} "
              f"<=5: {r['n_le_5']} ({r['share_le_5']:.0%}) <=3: {r['share_le_3']:.0%} max={r['max']}")
    print(f"wind speed only: {res['wind_speed_only_share']:.0%}; PV papers using lagged power: "
          f"{res['pv_share_using_lagged_power']:.0%}")
    for k, v in top.items():
        print(f"\ntop features {k}:\n{v.round(2).to_string()}")
    print("\ncoverage:")
    for dom, s in cov_sum.items():
        print(f"  {dom}: {s['n_channels']} channels, never used {s['never_used']} ({s['share_never_used']:.0%}), "
              f"< 10% of papers {s['used_by_lt_10pct']} ({s['share_used_by_lt_10pct']:.0%})\n"
              f"     used by >= 10%: {s['used_by_ge_10pct']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
