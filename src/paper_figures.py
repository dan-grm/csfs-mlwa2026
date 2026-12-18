#!/usr/bin/env python3
"""
Redraw every paper figure (vector PDF + PNG) from the tables already saved in $REPORT_DIR, without
the raw results, and optionally copy them into the LaTeX repo under their paper names.

Each figure is drawn by the plotting function of the script that produces it (paper_style.py holds
the shared names, sizes and colours). Nothing is re-analysed here: where a figure needs statistics
(the CD diagrams) they are recomputed from the saved per-dataset table and checked against the
saved JSON; a mismatch aborts. Tables and JSONs in $REPORT_DIR are never rewritten (Q2 and the
renewables sections are re-run into a temporary directory, compared, and only the figures copied).

    uv run src/paper_figures.py                                   # redraw into report/
    uv run src/paper_figures.py --paper-dir ../overleaf-mlwa2026/figures
    uv run src/paper_figures.py --only q2 x8

X1 (literature) is not handled here: re-run `analyze_x1.py` (cheap, reads the literature CSVs).
"""

import argparse
import json
import logging
import math
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config.constants import Paths  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.WARNING)  # PDF font subsetting is chatty at INFO

# report file (relative to $REPORT_DIR, without suffix) -> paper figure basename
PAPER_NAMES = {
    "x1/x1_features_per_paper": "lit_features_per_paper",
    "x1/x1_top_features": "lit_top_features",
    "fs_q2/q2_cd_performance_all": "bench_cd_performance_all",
    "fs_q2/q2_cd_runtime_all": "bench_cd_runtime_all",
    "fs_q2/q2_cd_performance_regression": "bench_cd_performance_regression",
    "fs_q2/q2_cd_runtime_regression": "bench_cd_runtime_regression",
    "fs_q2/q2_pareto": "bench_pareto_regression",
    "fs_q2/q2_pareto_per_dataset": "bench_pareto_per_dataset",
    "fs_q2/year_baseline_drift": "bench_baseline_drift_year",
    "fs_q3/anchor_validation": "bench_anchor_validation",
    "fs_x2/x2_cd_performance": "bench_blocks_cd_performance",
    "fs_budget/budget_curves": "bench_budget_curves",
    "fs_budget/rank_vs_budget": "bench_rank_vs_budget",
    "fs_confirmatory/confirmatory_cd_performance": "confirmatory_cd_performance",
    "renewables_paper/a1_cd_all": "re_cd_fixed_budget_all",
    "renewables_paper/a1_cd_wind": "re_cd_fixed_budget_wind",
    "renewables_paper/a1_cd_pv": "re_cd_fixed_budget_pv",
    "renewables_paper/re3_cd_clustering": "re_clustering_ablation_cd",
    "renewables_paper/a3_total_fs_runtime": "re_fleet_runtime",
    "renewables_paper/a3_adaptive_counts": "re_adaptive_counts",
    **{f"x8/x8_selection_freq_{d}": f"re_selection_freq_{d}" for d in ["wind", "pv"]},
}


# ------------------------------------------------------------------------------------- checks
def _same(a, b, path="") -> list[str]:
    """Differences between two JSON-like objects (floats compared with rel. tol. 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        return out + [d for k in set(a) & set(b) for d in _same(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def check_stats(new: dict, saved: dict, what: str) -> None:
    keys = ["friedman_stat", "friedman_p", "cd", "n_datasets", "k_methods", "avg_ranks"]
    diffs = _same({k: new[k] for k in keys}, {k: saved[k] for k in keys})
    if diffs:
        raise SystemExit(f"[{what}] recomputed statistics differ from the saved ones:\n  " + "\n  ".join(diffs))
    print(f"[{what}] statistics identical to the saved JSON")


def check_tables(new_dir: Path, ref_dir: Path, names: list[str], what: str) -> None:
    for n in names:
        a, b = new_dir / n, ref_dir / n
        if n.endswith(".json"):
            diffs = _same(json.load(open(a)), json.load(open(b)))
        else:
            da, db = pd.read_csv(a), pd.read_csv(b)
            key = da.columns[0]
            if key in db.columns and da[key].is_unique and db[key].is_unique:
                # Row order of tied values can differ between machines; compare by key.
                da = da.sort_values(key).reset_index(drop=True)
                db = db.sort_values(key).reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(da, db, check_exact=False, rtol=1e-9, atol=1e-12)
                diffs = []
            except AssertionError as e:
                diffs = [str(e)]
        if diffs:
            raise SystemExit(f"[{what}] {n} differs from {b}:\n  " + "\n  ".join(diffs[:20]))
    print(f"[{what}] {len(names)} tables identical to {ref_dir}")


def copy_figs(src_dir: Path, dst_dir: Path, stems: list[str]) -> None:
    for s in stems:
        for suf in (".pdf", ".png"):
            shutil.copy2(src_dir / f"{s}{suf}", dst_dir / f"{s}{suf}")


# ------------------------------------------------------------------------------------- figures
def q2(rep: Path) -> None:
    from analyze_fs_benchmark import report_q2

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        report_q2(pd.read_csv(rep / "fs_q2/q2_runs.csv"), tmp, "lgbm")
        check_tables(tmp, rep / "fs_q2", ["q2_stats.json", "q2_method_summary_regression.csv",
                                         "q2_pivot_performance.csv", "q2_pivot_runtime.csv",
                                         "q2_selection_quality.csv"], "q2")
        copy_figs(tmp, rep / "fs_q2", ["q2_cd_performance_all", "q2_cd_runtime_all",
                                       "q2_cd_performance_regression", "q2_cd_runtime_regression",
                                       "q2_pareto", "q2_pareto_per_dataset"])


def dev(rep: Path) -> None:
    from analyze_dev_figures import plot_anchor, plot_drift

    plot_anchor(pd.read_csv(rep / "fs_q3/anchor_validation.csv", index_col=0), rep / "fs_q3/anchor_validation.png")
    plot_drift(pd.read_csv(rep / "fs_q2/year_baseline_drift.csv"), rep / "fs_q2/year_baseline_drift.png")


def x2(rep: Path) -> None:
    from analyze_fs_benchmark import cd_diagram
    from analyze_fs_x2 import HIER0, HIER2, RAND2, SFS, SING0, SING2

    perf = pd.read_csv(rep / "fs_x2/x2_pivot_performance.csv", index_col=0)
    arms6 = [SFS, HIER2, SING2, RAND2, HIER0, SING0]
    new = cd_diagram(perf[arms6], higher_is_better=True, title="", out=rep / "fs_x2/x2_cd_performance.png")
    check_stats(new, json.load(open(rep / "fs_x2/x2_results.json"))["cd"], "x2")


def confirmatory(rep: Path) -> None:
    from analyze_fs_benchmark import cd_diagram

    perf = pd.read_csv(rep / "fs_confirmatory/confirmatory_pivot_performance.csv", index_col=0)
    new = cd_diagram(perf, higher_is_better=True, title="",
                     out=rep / "fs_confirmatory/confirmatory_cd_performance.png")
    check_stats(new, json.load(open(rep / "fs_confirmatory/confirmatory_hypotheses.json"))["H3"], "confirmatory")


def budget(rep: Path) -> None:
    from analyze_budget_sweep import per_dataset_curves, plot_rank_vs_budget

    plot_rank_vs_budget(pd.read_csv(rep / "fs_budget/rank_vs_budget.csv"), rep / "fs_budget/rank_vs_budget.png")
    adaptive_csv = rep / "fs_budget/budget_adaptive_runs.csv"
    if not adaptive_csv.exists():
        print("[budget] SKIP budget_curves: needs fs_budget/budget_adaptive_runs.csv (written by "
              "analyze_budget_sweep.py from fs_benchmark_results/adaptive); the CSFS-auto points would be missing")
        return
    per_dataset_curves(pd.read_csv(rep / "fs_budget/budget_runs.csv"), pd.read_csv(adaptive_csv),
                       rep / "fs_budget", "lgbm")


def renewables(rep: Path) -> None:
    import report_renewables as rr

    src = rep / "renewables_paper"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in ["runs.csv", "features.csv"]:
            shutil.copy2(src / f, tmp / f)
        rr.OUT = tmp
        runs = pd.read_csv(tmp / "runs.csv", dtype={"asset": str})
        re1 = runs[(runs.re == "re1") & runs.complete].copy()
        rr.a1_performance(re1)
        rr.a3_efficiency(re1, runs)
        rr.re3_clustering(runs, re1)
        check_tables(tmp, src, ["a1_cd_stats.json", "a1_rel_rmse_summary.csv", "a1_block_rel_rmse.csv",
                                "a1_wtl_csfsbalanced_vs_sfs.csv", "a3_total_fs_runtime.csv",
                                "a3_adaptive_counts.csv", "re3_clustering_ablation.csv", "re3_cd_stats.json"],
                     "renewables")
        copy_figs(tmp, src, ["a1_cd_all", "a1_cd_wind", "a1_cd_pv", "a3_total_fs_runtime",
                             "a3_adaptive_counts", "re3_cd_clustering"])


def x8(rep: Path) -> None:
    from analyze_x8 import heatmaps

    heatmaps(pd.read_csv(rep / "x8/x8_selection_frequency.csv", dtype={"feature": str}), rep / "x8")


STEPS = {"q2": q2, "dev": dev, "x2": x2, "confirmatory": confirmatory, "budget": budget,
         "renewables": renewables, "x8": x8}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-dir", default=str(Paths.REPORT))
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    ap.add_argument("--paper-dir", default=None,
                    help="LaTeX figures/ dir: copy <paper name>.{pdf,png} there (all figures present in report/).")
    args = ap.parse_args()
    rep = Path(args.report_dir)
    for name in args.only:
        STEPS[name](rep)
    if args.paper_dir:
        dst = Path(args.paper_dir)
        for src, name in PAPER_NAMES.items():
            for suf in (".pdf", ".png"):
                f = rep / f"{src}{suf}"
                if f.exists():
                    shutil.copy2(f, dst / f"{name}{suf}")
                elif suf == ".pdf":
                    print(f"  not copied (no PDF yet): {src}")
        from paper_style import write_tex_colors

        write_tex_colors(dst / "paper_colors.tex")  # \input by the TikZ figures (csfs_flowchart_v2.tex)
        print(f"Copied paper figures and paper_colors.tex to {dst}")


if __name__ == "__main__":
    main()
