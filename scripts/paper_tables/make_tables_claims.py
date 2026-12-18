"""Sibling of make_tables.py: tight-margin (Q4), removal ledger (RE1 vs RE4), method configs.

Usage: uv run python make_tables_claims.py <REPORT_DIR> <REPO_DIR> <LATEX_DIR>
Every number is read from report artifacts or from the repo's configs/code (no hand-typed numbers).
"""
import inspect, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

R, REPO, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) / "tables"
sys.path.insert(0, str(REPO / "src"))
HDR = "%% AUTO-GENERATED from {src} (fs-for-renewable-energy-prediction). Re-generate rather than hand-edit numbers.\n"


def w(name, s):
    (O / name).write_text(s)
    print("wrote", name)


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


def sgn(x, d=3):
    s = f"{x:+.{d}f}"
    s = s[1:] if float(s) == 0 else s
    return s.replace("-", "$-$")


METRIC_TXT = {"r2": "$R^2$", "accuracy": "Accuracy", "macro_f1": "Macro-F1"}


def pc(x, d=1):
    s = f"{100 * x:+.{d}f}"
    return ("$\\pm$" + s[1:] if float(s) == 0 else s.replace("-", "$-$")) + "\\%"


# ---------------------------------------------------------------------------
# a) Q4 tight margin: csfs_balanced_tight (1%) - csfs_balanced (2%), per development dataset
# ---------------------------------------------------------------------------
q4 = R / "fs_q4_tight_margin" / "q2_runs.csv"
if not q4.exists():
    print(f"SKIP tab_tight_margin.tex: {q4} missing (needs fs_benchmark_results/q2 incl. csfs_balanced_tight)")
else:
    df = pd.read_csv(q4)
    sub = df[df.config.isin(["csfs_balanced", "csfs_balanced_tight"])]
    perf = sub.pivot_table(index=["dataset", "seed"], columns="config", values="perf_lgbm_vs_all")
    rt = sub.pivot_table(index=["dataset", "seed"], columns="config", values="runtime_s")
    nsel = sub.pivot_table(index="dataset", columns="config", values="n_selected", aggfunc="median")
    task = sub.groupby("dataset").task.first()
    metric = sub.groupby("dataset").perf_metric.first()
    paired = perf.dropna()
    d = (paired.csfs_balanced_tight - paired.csfs_balanced).groupby("dataset")
    t = pd.DataFrame({
        "delta": d.mean(),
        "sd": d.std(),
        "n_pos": d.apply(lambda s: int((s > 0).sum())),
        "n_neg": d.apply(lambda s: int((s < 0).sum())),
        "n": d.size(),
        # geometric mean of the per-seed runtime ratios (Sec. 4.5 averages runtime ratios geometrically)
        "rt_ratio": np.exp(np.log(rt.csfs_balanced_tight / rt.csfs_balanced).groupby("dataset").mean()),
    })
    # Grouping threshold: half a point of the score delta. CLAUDE.md treats ~0.01 as seed noise,
    # so |delta| < 0.005 is reported as "no effect".
    THR = 0.005
    t["group"] = pd.cut(t.delta, [-1e9, -THR, THR, 1e9], labels=["neg", "zero", "pos"])
    labels = {
        "pos": "1\\% margin better ($\\Delta > " + f"{THR}" + "$)",
        "zero": "No effect ($|\\Delta| < " + f"{THR}" + "$)",
        "neg": "1\\% margin worse ($\\Delta \\leq -" + f"{THR}" + "$)",
    }
    blocks = []
    for g in ["pos", "zero", "neg"]:
        tg = t[t.group == g].sort_values("delta", ascending=False)
        if not len(tg):
            continue
        rows = [f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{labels[g]}}}}} \\\\"]
        for ds, r in tg.iterrows():
            rows.append(
                f"\\quad {esc(ds)} & {task[ds][:3]}. & {METRIC_TXT.get(metric[ds], esc(metric[ds]))} & {sgn(r.delta)} $\\pm$ {r.sd:.3f} & "
                f"{r.n_pos}/{r.n - r.n_pos - r.n_neg}/{r.n_neg} & {r.rt_ratio:.2f} \\\\"
            )
        blocks.append("\n".join(rows))
    w("tab_tight_margin.tex", HDR.format(src="report/fs_q4_tight_margin/q2_runs.csv") + r"""\begin{table}
\caption{Tight NI margin on the development suite: CSFS with a 1\% instead of the default 2\% relative margin (everything else identical). $\Delta$perf is the paired difference (1\% $-$ 2\%), mean $\pm$ standard deviation over seeds, of the LightGBM test score relative to all features (positive = the 1\% margin is better); W/T/L counts seeds in which the 1\% margin is better/equal/worse; the runtime ratio is 1\%/2\%, geometric mean of the per-seed ratios. The direction of the effect differs between datasets; the mechanisms discussed in Section~\ref{sec:results_benchmark:anchor_margin} are possible explanations, not tested ones.}\label{tab:bench:tight_margin}
\centering\small
\begin{tabular}{@{}lllrrr@{}}
\toprule
Dataset & Task & Score & $\Delta$perf & W/T/L & Runtime ratio \\
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    print(t.sort_values("delta").to_string())

# ---------------------------------------------------------------------------
# b) Removal ledger: fixed-budget CSFS (RE1) vs CSFS-auto (RE4), paper view
# ---------------------------------------------------------------------------
led = pd.read_csv(R / "renewables_paper" / "removal_ledger.csv", dtype={"asset": str})
summ = pd.read_csv(R / "renewables_paper" / "ledger_summary.csv")
arms = {("re1", "csfs-balanced"): "CSFS (25\\% budget)", ("re4", "csfs-balanced-adaptive"): "CSFS-auto"}
led = led[[(r, m) in arms for r, m in zip(led.re, led.method)]]
# Paper labels: forecast_available = weather-driven (wd), digital_twin = dt.
cells = [("wind", "forecast_available", "\\scen{Wind}{WD}"), ("wind", "digital_twin", "\\scen{Wind}{DT}"),
         ("pv", "forecast_available", "\\scen{PV}{WD}"), ("pv", "digital_twin", "\\scen{PV}{DT}")]
rows, ledger_numbers = [], []
for dom, ft, lab in cells:
    for (re_, m), mlab in arms.items():
        x = led[(led.domain == dom) & (led.fs_type == ft) & (led.re == re_) & (led.method == m)]
        s = summ[(summ.re == re_) & (summ.domain == dom) & (summ.fs_type == ft) & (summ.method == m)].iloc[0]
        assert len(x) == s.n_removals and abs(x.passed.mean() - s.share_passed) < 1e-3, (lab, mlab)
        cert = x[x.passed].max_cost_rel
        n_runs_total = {"wind": 12, "pv": 30}[dom]
        first = lab if re_ == "re1" else ""
        rows.append(
            f"{first} & {mlab} & {len(x)} & {x.run_name.nunique()}/{n_runs_total} & {100 * x.passed.mean():.0f}\\% & "
            f"{pc(cert.median())} & {pc(cert.quantile(0.9))} & {pc(x.max_cost_rel.quantile(0.9))} \\\\"
        )
        ledger_numbers.append((lab, mlab, len(x), x.passed.mean(), cert.median(), cert.quantile(0.9)))
    if lab != "\\scen{PV}{DT}":
        rows.append("\\midrule")
# runs per domain: 4 turbines / 10 PV stations x 3 seeds (exp_configs/matrices/renewables_re{1,4}_*.yaml)
w("tab_re_ledger.tex", HDR.format(src="report/renewables_paper/removal_ledger.csv (analyze_renewables.py ledger --view paper)") + r"""\begin{table}
\caption{Feature removal audit on the renewable assets: every accepted CSFS removal, for the fixed 25\% budget (CSFS) and for adaptive stopping (CSFS-auto). Certified: share of removals that passed the NI test (the rest are fallbacks that remove the best candidate when none passes, to reach the budget). Cost: certified worst-case validation cost of a removal, $-\mathrm{LB}/\mathrm{RMSE}_{\text{base}}$ at 95\% confidence, in \% of the baseline RMSE (negative = certified improvement); median and 90th percentile over certified removals, and 90th percentile over all removals. Runs: runs with at least one removal / all runs.}\label{tab:re_ledger}
\centering\small
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & & & & & \multicolumn{2}{c}{Cost, certified} & Cost, all \\
\cmidrule(lr){6-7}\cmidrule(lr){8-8}
Cell & Arm & Removals & Runs & Certified & Median & P90 & P90 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
for r in ledger_numbers:
    print("ledger", r)

# ---------------------------------------------------------------------------
# c) Method configurations (values read from exp_configs and src/)
# ---------------------------------------------------------------------------
from feature_selection.spec import BaselineSpec, FeatureSelectionSpec  # noqa: E402
from feature_selection import baselines as bl  # noqa: E402

E = REPO / "exp_configs"
q2 = yaml.safe_load((E / "fs_grid_q2.yaml").read_text())
q2c = {c["name"]: c for c in q2["configs"]}
base = yaml.safe_load((E / "base.yaml").read_text())
M = E / "matrices"
mx = {k: yaml.safe_load((M / f"renewables_{k}.yaml").read_text())["dimensions"]
      for k in ["re1_csfs_balanced", "re1_csfs_quality", "re1_csfs_fast", "re4_adaptive", "re1_sfs",
                "re1_filters", "re1_baselines"]}
fs_spec_defaults = {f: FeatureSelectionSpec.model_fields[f].default for f in ["fast_mode", "bootstrap_sample_size"]}
bs = BaselineSpec()


def ni_of(dim):
    return dim["feature_selection"]["non_inferiority"]


def cl_of(dim):
    return dim["feature_selection"]["clustering"]


# Consistency checks: benchmark grid and renewables matrices define the same CSFS arms.
for grid, mat in [("csfs_balanced", "re1_csfs_balanced"), ("csfs_quality", "re1_csfs_quality"),
                  ("csfs_fast", "re1_csfs_fast")]:
    a, n, c = q2c[grid]["args"], ni_of(mx[mat]), cl_of(mx[mat])
    assert a["clustering-method"] == c["method"] and a["clustering-distance"] == c["distance"]
    assert a["clustering-linkage"] == c["linkage"] and a["clustering-group-size"] == c["group_size"]
    assert a["ni-test"] == n["test"] and float(a.get("ni-margin", 0.0)) == float(n["margin"])
    assert a.get("ni-anchor", "moving") == n["anchor"], grid
    assert bool(a.get("collapse-redundant", False)) == bool(mx[mat]["feature_selection"].get("collapse_redundant", False))
auto = mx["re4_adaptive"]["feature_selection"]
assert ni_of(mx["re4_adaptive"]) == ni_of(mx["re1_csfs_balanced"]) and cl_of(mx["re4_adaptive"]) == cl_of(mx["re1_csfs_balanced"])

bal_n, bal_c = ni_of(mx["re1_csfs_balanced"]), cl_of(mx["re1_csfs_balanced"])
q_n, f_n = ni_of(mx["re1_csfs_quality"]), ni_of(mx["re1_csfs_fast"])
mrmr_rel = q2c["mrmr"]["args"]["mrmr-relevance"]
assert mrmr_rel == bs.relevance and q2c["powershap"]["args"]["powershap-iterations"] == bs.power_iterations
assert q2c["stability"]["args"]["stability-base"] == bs.base_method
ps_alpha = inspect.signature(bl.PowerSHAPSelector).parameters["alpha"].default
bo_alpha = inspect.signature(bl.BorutaSelector).parameters["alpha"].default
assert bs.alpha_for("powershap") == ps_alpha and bs.alpha_for("boruta") == bo_alpha
ps_est = inspect.signature(bl.PowerSHAPSelector).parameters["estimator_name"].default
hpo = base["hpo"]; ev = base["evaluation"]
from omegaconf import OmegaConf  # noqa: E402
from run_single_experiment import build_automl_settings  # noqa: E402
_cfg = OmegaConf.create(base); _cfg.hpo.mode = "per_iteration"
aml, _ = build_automl_settings(_cfg, "lgbm")
assert aml["time_budget"] is None and aml["eval_method"] == "holdout"
# Budget per cell: numerators from the matrix constraints, denominators from its header comment.
import re  # noqa: E402
_mtxt = (M / "renewables_re1_csfs_balanced.yaml").read_text()
_den = dict(re.findall(r"(wind-fa|wind-dt|pv-fa|pv-dt) \d+/(\d+)", _mtxt))
_num = {}
for c in yaml.safe_load(_mtxt)["constraints"]:
    w_ = c["when"]
    if "dataset.type" in w_:
        key = f"{w_['dataset.domain']}-{'fa' if w_['dataset.type'] == 'forecast_available' else 'dt'}"
        _num[key] = c["then"]["feature_selection.n_features"]
_scen = {"wind-fa": "\\scen{Wind}{WD}", "wind-dt": "\\scen{Wind}{DT}", "pv-fa": "\\scen{PV}{WD}", "pv-dt": "\\scen{PV}{DT}"}   # \scen: overleaf preamble macro
budget_txt = ", ".join(f"{_scen[k]} {_num[k]}/{_den[k]}" for k in ["wind-fa", "wind-dt", "pv-fa", "pv-dt"])
hpo_mode = {k: mx[k]["hpo"]["mode"] for k in mx}
anchor_txt = {"best": "best (high-water mark)", "moving": "moving (previous set)", "original": "original"}


def margin_txt(n):
    return "0 (exact)" if float(n["margin"]) == 0 else f"{100 * float(n['margin']):g}\\% {n['margin_mode']}"


csfs_common = (f"{bal_c['method']} clustering, {bal_c['distance'].capitalize()} distance, {bal_c['linkage']} linkage, "
               f"group size {bal_c['group_size']} ($\\lceil p/{bal_c['group_size']}\\rceil$ blocks); "
               f"NI test {bal_n['test'].replace('_', ' ')}, $\\alpha={bal_n['alpha']}$, alpha adjustment {bal_n['alpha_adjustment']}, "
               f"{fs_spec_defaults['bootstrap_sample_size']} validation bootstrap samples; "
               f"{'first-accept' if fs_spec_defaults['fast_mode'] else 'best-of-iteration'}; "
               "block removal, then single-feature fallback")
rows = [
    ("CSFS", f"{csfs_common}; margin {margin_txt(bal_n)}; anchor {anchor_txt[bal_n['anchor']]}; "
             "fixed budget: if nothing passes NI, the best candidate is removed (uncertified)"),
    ("CSFS-auto", f"as CSFS, plus early stopping (stop when nothing passes NI; floor {auto['n_features']} features); "
                  f"single validation split ($K={base['feature_selection']['non_inferiority']['n_val_folds']}$)"),
    ("CSFS (margin 0\\%)", f"as CSFS, margin {margin_txt(q_n)}, anchor {anchor_txt[q_n['anchor']]} (ablation)"),
    ("CSFS (margin 5\\%)", f"as CSFS, margin {margin_txt(f_n)}, anchor {anchor_txt[f_n['anchor']]}, "
                           "plus cluster-collapse tier (keep the medoid of a block) (ablation)"),
    ("SFS", "backward sequential feature selection (scikit-learn), same model and temporal validation split as CSFS"),
    ("Filter (F-value)", "univariate $F$-statistic (\\texttt{f\\_regression} / \\texttt{f\\_classif}), top-$k$"),
    ("Filter (MI)", "mutual information (\\texttt{mutual\\_info\\_regression} / \\texttt{mutual\\_info\\_classif}, scikit-learn defaults), top-$k$"),
    ("mRMR", f"greedy, quotient criterion; relevance {mrmr_rel.upper() if mrmr_rel == 'mi' else '$F$-statistic'}, "
             "redundancy mean $|$Pearson correlation$|$ with the selected features"),
    ("Boruta", f"BorutaPy, random forest (max depth {bs.max_depth}, $n_{{\\text{{trees}}}}$ auto), {bs.max_iter} iterations, "
               f"$\\alpha={bo_alpha}$; cut to $k$ by Boruta rank, ties broken by RF importance"),
    ("PowerSHAP", f"{'LightGBM' if ps_est == 'lgbm' else ps_est} (default hyperparameters), {bs.power_iterations} power iterations, "
                  f"{bs.val_fraction:g} SHAP hold-out; ranked by $p$-value (share of iterations not beating the random feature), "
                  "then mean $|$SHAP$|$, top-$k$"),
    ("Stability sel.", f"{bs.base_method.capitalize()} path ({bl.StabilitySelector.N_LAMBDAS} penalties down to "
                       f"${bl.StabilitySelector.LAMBDA_MIN_RATIO:g}\\,\\lambda_{{\\max}}$), {bs.n_subsamples} subsamples of "
                       f"{bs.sample_fraction:g} of the rows; penalty region with at most $k$ selected features on average; "
                       "top-$k$ by maximum selection probability"),
]
setup = [
    ("Renewables model", f"LightGBM tuned with FLAML (its default LightGBM search space): up to {aml['max_iter']} trials"
                         f"{' with early stopping' if aml.get('early_stop') else ''} (no time budget), "
                         f"{aml['train_time_limit']}\\,s per trial, {aml['split_type']}-ordered {aml['split_ratio']:.0%} hold-out, "
                         f"{aml['metric'].upper()}".replace("%", "\\%")),
    ("HPO during selection", f"CSFS variants: {hpo_mode['re1_csfs_balanced'].replace('_', ' ')} (re-tuned each iteration); "
                             f"SFS: once on all features (mode ``{hpo_mode['re1_sfs']}''); filters and baselines: none"),
    ("Test evaluation", f"renewables: final model re-tuned on the selected set, {ev['n_test_fits']} test fits, "
                        f"{ev['n_bootstrap_samples']} test bootstrap samples; temporal split, test ratio {base['test_ratio']}, "
                        f"validation ratio {base['feature_selection']['val_ratio']:.3g}, gap {base['gap']}; "
                        "benchmarks: same ratios and positional split after shuffling the rows with the run seed "
                        "(synthetic data: not shuffled), gap of about 24 rows, not stratified"),
    ("Budget", f"fixed 25\\% of the features ({budget_txt}); "
               f"3 seeds ({', '.join(map(str, mx['re1_csfs_balanced']['random_seed']))})"),
    ("Benchmark model", f"LightGBM, default hyperparameters (no HPO); {q2['n_bootstrap']} validation bootstrap samples; "
                        "budget 25\\% of the features (synthetic: number of informative groups)"),
]
body = "\n".join(f"{a} & {b} \\\\" for a, b in rows) + "\n\\midrule\n" + \
       "\\multicolumn{2}{@{}l}{\\emph{Downstream model and evaluation}} \\\\\n" + \
       "\n".join(f"{a} & {b} \\\\" for a, b in setup)
w("tab_method_configs.tex",
  HDR.format(src="exp_configs/{base.yaml,fs_grid_q2.yaml,matrices/renewables_re1_*.yaml,matrices/renewables_re4_adaptive.yaml}, "
                 "src/feature_selection/{spec.py,baselines.py,feature_selection.py}, src/run_single_experiment.py")
  + "%% CSFS arms checked equal between exp_configs/fs_grid_q2.yaml (benchmark) and exp_configs/matrices/renewables_re1_csfs_*.yaml.\n"
  + "%% Test fits / FLAML settings: src/run_single_experiment.py (build_automl_settings, test-fit loop); baseline defaults: src/feature_selection/spec.py BaselineSpec.\n"
  + r"""\begin{table}
\caption{Configuration of every feature-selection method and of the downstream model. CSFS is frozen; the two margin variants are reported only as an ablation. $k$ is the feature budget.}\label{tab:app:configs}
\centering\small
\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.72\linewidth}@{}}
\toprule
Method & Configuration \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
