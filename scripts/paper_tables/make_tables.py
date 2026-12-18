import json, sys, pandas as pd
R = sys.argv[1]; P = sys.argv[2]; O = sys.argv[3] + "/tables"
HDR = "%% AUTO-GENERATED from {src} (fs-for-renewable-energy-prediction). Re-generate rather than hand-edit numbers.\n"
def w(name, s): open(f"{O}/{name}", "w").write(s)
def f3(x): return f"{x:.3f}"
def pct(x):
    s = f"{100*x:+.1f}"
    return ("$\\pm$0.0" if s == "-0.0" else s) + "\\%"
def pv(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def pveq(p): return "<0.001" if p < 0.001 else f"={p:.3f}"
def cnt(x): return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"

# 1 benchmark datasets
m = pd.read_csv(f"{P}/benchmark_meta_features.csv")
# class balance of the classification datasets (seed 42; covertype: its 100k-row subsample),
# from paper/benchmark_class_balance.csv; "--" for regression
cb = pd.read_csv(f"{P}/benchmark_class_balance.csv").set_index("dataset")
assert set(cb.index) == set(m.dataset[m.task == "classification"]), "class balance must cover the classification datasets"
def classes(r):
    if r.dataset not in cb.index: return "--"
    s_ = 100 * cb.loc[r.dataset, "minority_share"]
    return f"{cb.loc[r.dataset, 'n_classes']} ({s_:.2f}\\%)" if s_ < 1 else f"{cb.loc[r.dataset, 'n_classes']} ({s_:.1f}\\%)"
rows = "\n".join(f"{r.dataset.replace('_','\\_')} & {r.task[:3]}. & {classes(r)} & {r.n_rows:,} & {r.n_features} & {r.mean_abs_corr:.2f} & {r.eff_rank_ratio:.2f} \\\\" for r in m.itertuples())
w("tab_benchmark_datasets.tex", HDR.format(src="paper/benchmark_meta_features.csv, paper/benchmark_class_balance.csv") + r"""\begin{table}
\caption{Development benchmark suite (17 datasets): synthetic datasets with ground-truth relevant features and the real-world suite of \citet{gorishniy2021revisiting,cherepanova2023performance}. Large datasets are capped at 100k rows. Classes: number of classes and share of the smallest class in brackets (covertype: in the 100k-row subsample of seed 42). Redundancy is summarised by the mean absolute pairwise correlation and the effective-rank ratio.}\label{tab:benchmark_datasets}
\centering\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Dataset & Task & Classes & Rows & Features & Mean $|\rho|$ & Eff.\ rank ratio \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# 1b confirmatory (held-out) suite: OpenML-CTR23
c = pd.read_csv(f"{P}/confirmatory_meta_features.csv")
assert len(c) == 12 and (c.task == "regression").all(), "confirmatory suite must be 12 regression datasets"
def crow(r):
    rows_ = f"{r.n_rows:,}" + (f" ({r.n_rows_full:,})" if r.n_rows_full != r.n_rows else "")
    metric = {"neg_rmse": "RMSE", "neg_mae": "MAE"}[r.scoring]
    return f"{r.dataset.removeprefix('ctr23_').replace('_','\\_')} & {r.openml_id} & {rows_} & {r.n_features} & {metric} & {r.mean_abs_corr:.2f} & {r.eff_rank_ratio:.2f} \\\\"
w("tab_confirmatory_datasets.tex", HDR.format(src="paper/confirmatory_meta_features.csv") + r"""\begin{table}
\caption{Held-out confirmatory suite: 12 regression datasets from OpenML-CTR23~\citep{fischer2023openmlctr23}, selected by a pre-specified rule (not in the development suite, 8--200 features, at least 1,000 complete rows, no column with more than 20\% missing values; of the qualifying datasets, the 12 with the most features) and never used during development. Rows are capped at 50k (uncapped count in parentheses). The metric is the pre-specified selection score used inside the feature selectors (MAE for heavily right-skewed targets, otherwise RMSE); all reported results are test $R^2$. Redundancy measures as in Table~\ref{tab:benchmark_datasets}.}\label{tab:confirmatory_datasets}
\centering\small
\begin{tabular}{@{}lrrrlrr@{}}
\toprule
Dataset & OpenML ID & Rows & Features & Metric & Mean $|\rho|$ & Eff.\ rank ratio \\
\midrule
""" + "\n".join(crow(r) for r in c.itertuples()) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

import numpy as np
def sgn(x, d=1):
    """Signed number; a value that rounds to zero is printed without sign."""
    t = f"{x:+.{d}f}"
    t = t[1:] if float(t) == 0 else t
    return t.replace("-", "$-$")
def pm(mean, sd, d=1, scale=100):   # mean +- SD (signed), e.g. relative errors in %
    return f"{sgn(scale*mean,d)} $\\pm$ {scale*sd:.{d}f}"
def miqr(series, d=1, scale=100):     # median [Q1, Q3] (signed)
    q1, med, q3 = (scale*series.quantile(q) for q in (.25, .5, .75))
    return f"{sgn(med,d)} [{sgn(q1,d)}, {sgn(q3,d)}]"
def cnt_iqr(series):
    q1, med, q3 = (series.quantile(q) for q in (.25, .5, .75))
    return f"{cnt(med)} [{cnt(q1)}, {cnt(q3)}]"

# 2 selection quality (mean +- SD over datasets x seeds, from per-run data)
q = pd.read_csv(f"{R}/fs_q2/q2_runs.csv").dropna(subset=["sel_f1"])
ref = pd.read_csv(f"{R}/fs_q2/q2_selection_quality.csv").set_index("config")
cols = ["sel_precision","sel_recall","sel_f1","sel_group_recall","sel_redundant_picks"]
g = q.groupby("config")[cols].agg(["mean","std"])
assert np.allclose(g.xs("mean",axis=1,level=1).loc[ref.index].values, ref.values, atol=1e-6), "selection quality mismatch"
names = {"csfs_balanced":"CSFS","csfs_quality":"CSFS (margin 0\\%)","csfs_fast":"CSFS (margin 5\\%)","sfs_backward":"SFS","mrmr":"mRMR","stability":"Stability sel.","powershap":"PowerSHAP","boruta":"Boruta","filter_mutinfo":"Filter (MI)","filter_fvalue":"Filter (F-value)"}
def ms(c, col, d=2): return f"{g.loc[c,(col,'mean')]:.{d}f} $\\pm$ {g.loc[c,(col,'std')]:.{d}f}"
# paired F1 comparison vs CSFS per (dataset, seed): win/tie/loss + Wilcoxon (zsplit), Holm-adjusted
from scipy.stats import wilcoxon
pf = q.pivot_table(index=["dataset","seed"], columns="config", values="sel_f1")
wtl, praw = {}, {}
for c in ref.index:
    if c == "csfs_balanced": continue
    x = (pf["csfs_balanced"] - pf[c]).dropna()
    wtl[c] = ((x > 1e-9).sum(), (x.abs() <= 1e-9).sum(), (x < -1e-9).sum())
    praw[c] = wilcoxon(x, zero_method="zsplit").pvalue
order = sorted(praw, key=praw.get); m_ = len(order); padj = {}; run = 0.0
for i, c in enumerate(order):
    run = max(run, min(1.0, (m_ - i) * praw[c])); padj[c] = run
def cmp_cell(c):
    if c == "csfs_balanced": return "---"
    w_, t_, l_ = wtl[c]; p_ = padj[c]
    ps = "$<$0.001" if p_ < 0.001 else f"{p_:.3f}"
    return f"{w_}/{t_}/{l_} ({ps})"
rows = "\n".join(f"{names.get(c,c)} & " + " & ".join(ms(c,col) for col in cols) + f" & {cmp_cell(c)} \\\\" for c in ref.index)
n_runs = int(q.groupby("config").size().max())
print("Holm-adjusted p:", {k: round(v, 4) for k, v in padj.items()}, "W/T/L:", wtl)
w("tab_selection_quality.tex", HDR.format(src="report/fs_q2/q2_runs.csv") + r"""\begin{table}
\caption{Selection quality on the five synthetic datasets with known ground truth: mean $\pm$ standard deviation over datasets and seeds (""" + str(n_runs) + r""" runs per method). On linear-redundant, the redundant features are exact linear combinations of the informative ones, so selections are scored against the span of the informative features: every selected informative or redundant feature counts as correct, and recall is the share of the informative subspace covered. For CSFS, SFS, and mRMR, precision, recall, and F1 coincide because they select as many features as there are relevant ones and no redundant copies. Group recall: share of informative feature groups (on linear-redundant: of the informative subspace) represented in the selection; redundant picks: number of selected features that duplicate already covered information; both over the four datasets with redundancy (20 runs per method). W/T/L: runs (dataset $\times$ seed) in which CSFS has a higher/equal/lower F1 than the method; $p$: paired Wilcoxon signed-rank test on F1 (zero differences split between the signs), Holm-adjusted over the nine comparisons.}\label{tab:selection_quality}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Method & Precision & Recall & F1 & Group recall & Redundant picks & W/T/L ($p$) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 2b non-inferiority of CSFS vs SFS on the development suite (per-dataset evidence for RQ1)
ni = pd.read_csv(f"{R}/fs_q2/q2_ni_vs_sfs.csv").set_index("dataset")
ns = json.load(open(f"{R}/fs_q2/q2_stats.json"))["ni_vs_sfs"]
h1q2 = json.load(open(f"{R}/fs_confirmatory/confirmatory_hypotheses.json"))["H1_q2_all"]
delta = ns["delta"]
assert len(ni) == ns["n_datasets"] == h1q2["n_datasets"] == 17, "NI table: expected 17 datasets"
assert np.isclose(ni["diff"].median(), ns["median_diff"]) and int(ni["within_delta"].sum()) == ns["n_within_delta"], "NI table mismatch"
assert np.isclose(ns["p_value"], h1q2["p_value"]) and ns["n_within_delta"] == h1q2["n_within_delta"], "NI: Q2 stats disagree with confirmatory H1_q2_all"
assert np.allclose(ni["diff"].sort_index(), pd.Series(h1q2["per_dataset_diff"]).sort_index()), "NI: per-dataset d mismatch"
metric_of = pd.read_csv(f"{R}/fs_q2/q2_runs.csv").groupby("dataset")["perf_metric"].first()
metric_name = {"r2": "$R^2$", "accuracy": "acc.", "macro_f1": "macro-F1"}
order_ni = [d_ for d_ in m.dataset if d_ in ni.index]   # dataset order of tab_benchmark_datasets
x2_total = json.load(open(f"{R}/fs_x2/x2_results.json"))["decomposition_geomean"]["hier_2%/sfs"]
assert np.isclose(ns["runtime_geomean_ratio"], x2_total), "NI table: runtime ratio disagrees with X2 decomposition"
n_feat = m.set_index("dataset")["n_features"]
def secs(x):   # runtime in seconds: one decimal below 10 s, else integer with thousands separator
    if x < 0.05: return "$<$0.1"
    return f"{x:.1f}" if x < 10 else f"{x:,.0f}".replace(",", "{,}")
def d_txt(x):  # like sgn(x, 3), but a nonzero d that rounds to zero keeps its sign (+0.000 / -0.000), so ties are visible
    return sgn(x, 3) if abs(x) <= 1e-9 or abs(x) >= 0.0005 else ("+0.000" if x > 0 else "$-$0.000")
def ni_row(ds):
    r = ni.loc[ds]
    name = ds.replace("_", "\\_") + ("$^\\dagger$" if int(r.n_seeds) == 3 else "")
    cells = [name, metric_name[metric_of[ds]], f"{int(n_feat[ds])}", f"{int(r.budget_k)}",
             f"{sgn(r.csfs_balanced_mean,3)} $\\pm$ {r.csfs_balanced_sd:.3f}",
             f"{sgn(r.sfs_backward_mean,3)} $\\pm$ {r.sfs_backward_sd:.3f}",
             d_txt(r["diff"]) if r.within_delta else f"\\textbf{{{d_txt(r['diff'])}}}",
             secs(r.csfs_balanced_runtime_s), secs(r.sfs_backward_runtime_s),
             f"{1 / r.runtime_ratio:.1f}$\\times$"]
    return " & ".join(cells) + " \\\\"
assert set(ni.n_seeds) == {3, 5}, "NI table: expected 5 seeds (3 on large datasets)"
med_sd = ns["median_seed_sd"]; gm = ns["runtime_geomean_ratio"]
# summary row: median d (W/T/L) and geometric means of the per-dataset mean runtimes. The ratio of the
# geometric means equals the geometric mean of the per-dataset ratios, so the row's speedup is 1/gm.
# The Delta columns (vs. all features, on R^2 / acc. / macro-F1) are not aggregated across metrics.
def gmean(s): return float(np.exp(np.log(s).mean()))
gm_csfs, gm_sfs = gmean(ni.csfs_balanced_runtime_s), gmean(ni.sfs_backward_runtime_s)
assert np.allclose(ni.runtime_ratio, ni.csfs_balanced_runtime_s / ni.sfs_backward_runtime_s), "NI: runtime_ratio is not CSFS/SFS of the seed-mean runtimes"
assert np.isclose(gm_csfs / gm_sfs, gm), "NI: summary-row geometric means disagree with the stored runtime ratio"
assert (ni["diff"] > 1e-9).sum() == ns["n_wins"] and (ni["diff"] < -1e-9).sum() == ns["n_losses"], "NI: W/T/L mismatch"
summary_row = " & ".join([r"Summary", "", "", "", "--", "--",
                          sgn(ns["median_diff"], 3) + f" ({ns['n_wins']}/{ns['n_ties']}/{ns['n_losses']})",
                          secs(gm_csfs), secs(gm_sfs), f"{1 / gm:.1f}$\\times$"]) + " \\\\"
w("tab_ni_vs_sfs.tex", HDR.format(src="report/fs_q2/q2_ni_vs_sfs.csv, report/fs_q2/q2_stats.json") + r"""\begin{table}
\caption{Per-dataset comparison of CSFS and SFS on the 17 development datasets. $p$: number of features; $k$: budget. $\Delta$: test score of the selected set minus that of the all-features model (LightGBM), mean $\pm$ standard deviation over seeds (five seeds; $^\dagger$three seeds); $d$: difference of the seed means, CSFS $-$ SFS; bold: $d < -\delta$ with $\delta=""" + f"{delta:g}" + r"""$. Runtime: mean selection time over seeds in seconds; speedup: SFS/CSFS runtime. Summary row: median $d$ with wins/ties/losses of CSFS (tie: identical seed means), and geometric means of the runtimes over datasets, so that the speedup equals the geometric mean of the per-dataset speedups; $\Delta$ is not aggregated because it is measured on different metrics. CSFS stays within $\delta$ on """ + f"{ns['n_within_delta']}/{ns['n_datasets']}" + r""" datasets; one-sided Wilcoxon signed-rank test of $\mathrm{median}(d) > -\delta$: $p""" + pveq(ns["p_value"]) + r"""$. The median seed standard deviation of a single method on a dataset is """ + f"{med_sd['csfs_balanced']:.3f}" + r""" (CSFS) and """ + f"{med_sd['sfs_backward']:.3f}" + r""" (SFS). CSFS is faster on """ + f"{ns['n_faster']}/{ns['n_datasets']}" + r""" datasets; two-sided paired Wilcoxon signed-rank test on the log runtime ratio: $p""" + pveq(ns["runtime_log_wilcoxon_p"]) + r"""$.}\label{tab:ni_vs_sfs}
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
 & & & & \multicolumn{3}{c}{Quality} & \multicolumn{3}{c}{Runtime} \\
\cmidrule(lr){5-7}\cmidrule(l){8-10}
Dataset & Metric & $p$ & $k$ & $\Delta$ CSFS & $\Delta$ SFS & $d$ & CSFS (s) & SFS (s) & Speedup \\
\midrule
""" + "\n".join(ni_row(ds) for ds in order_ni) + r"""
\midrule
""" + summary_row + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("NI vs SFS:", {k: ns[k] for k in ("median_diff", "n_within_delta", "n_wins", "n_ties", "n_losses", "p_value")})

# 2c all methods on the 10 regression datasets of the development suite (evidence for Sec. 5.2)
q2s = json.load(open(f"{R}/fs_q2/q2_stats.json"))
rk_perf = q2s["cd_performance_regression"]["avg_ranks"]; rk_rt = q2s["cd_runtime_regression"]["avg_ranks"]
qr = pd.read_csv(f"{R}/fs_q2/q2_runs.csv"); qr = qr[qr.task == "regression"]
Pr = qr.pivot_table(index="dataset", columns="config", values="perf_lgbm_vs_all", aggfunc="mean")
Rr = qr.pivot_table(index="dataset", columns="config", values="runtime_s", aggfunc="mean")
summ = pd.read_csv(f"{R}/fs_q2/q2_method_summary_regression.csv").set_index("config")
assert len(Pr) == q2s["cd_performance_regression"]["n_datasets"] == 10, "regression table: expected 10 datasets"
assert np.allclose(Pr.mean()[summ.index], summ.mean_perf_vs_all) and np.allclose(Rr.mean()[summ.index], summ.mean_runtime_s), "regression table: means disagree with q2_method_summary_regression.csv"
order_reg = sorted(rk_perf, key=lambda c: (rk_perf[c], c != "csfs_balanced"))
baselines6 = ["mrmr", "boruta", "powershap", "stability", "filter_fvalue", "filter_mutinfo"]
wtl_r, praw_r = {}, {}
for c in baselines6:
    x = Pr["csfs_balanced"] - Pr[c]
    wtl_r[c] = ((x > 1e-9).sum(), (x.abs() <= 1e-9).sum(), (x < -1e-9).sum())
    praw_r[c] = wilcoxon(x, zero_method="zsplit").pvalue   # same tie rule as tab_selection_quality
o_r = sorted(praw_r, key=praw_r.get); padj_r = {}; run = 0.0
for i, c in enumerate(o_r):
    run = max(run, min(1.0, (len(o_r) - i) * praw_r[c])); padj_r[c] = run
def reg_cmp(c):
    if c not in wtl_r: return "---"
    w_, t_, l_ = wtl_r[c]; p_ = padj_r[c]
    return f"{w_}/{t_}/{l_} ({'$<$0.001' if p_ < 0.001 else f'{p_:.3f}'})"
def reg_row(c):
    return " & ".join([names.get(c, c), f"{rk_perf[c]:.2f}",
                       f"{sgn(Pr[c].mean(),3)} $\\pm$ {Pr[c].std():.3f}", sgn(Pr[c].median(), 3),
                       f"{rk_rt[c]:.1f}", secs(Rr[c].mean()), secs(Rr[c].median()), reg_cmp(c)]) + " \\\\"
print("Regression baselines, Holm-adjusted p:", {k: round(v, 4) for k, v in padj_r.items()}, "W/T/L:", wtl_r)
w("tab_regression_baselines.tex", HDR.format(src="report/fs_q2/q2_runs.csv, q2_stats.json, q2_method_summary_regression.csv") + r"""\begin{table}
\caption{All methods on the """ + str(len(Pr)) + r""" regression datasets of the development suite (LightGBM), ordered by average performance rank (Fig.~\ref{fig:bench:baselines}a). $\Delta R^2$: test $R^2$ of the selected set minus that of the all-features model, seed-averaged per dataset; mean $\pm$ standard deviation and median over datasets. Runtime: selection time in seconds, mean and median over datasets; runtime rank as in Fig.~\ref{fig:app:cd_runtime_regression}. W/T/L: datasets on which CSFS has a higher/equal/lower $\Delta R^2$ than the baseline; $p$: paired Wilcoxon signed-rank test (zero differences split between the signs), Holm-adjusted over the six baselines.}\label{tab:regression_baselines}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Quality} & \multicolumn{3}{c}{Runtime} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Rank & Mean $\Delta R^2$ & Median & Rank & Mean (s) & Median (s) & W/T/L ($p$) \\
\midrule
""" + "\n".join(reg_row(c) for c in order_reg) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 3 speedup decomposition (X2): geometric mean + IQR of the per-dataset ratios
x2 = json.load(open(f"{R}/fs_x2/x2_results.json"))
d = x2["decomposition_geomean"]; fb = x2["factorial"]["blocks_at_2pct (hier vs sing)"]
xd = pd.read_csv(f"{R}/fs_x2/x2_speedup_decomposition.csv")
def gq(col):
    v = xd[col]; gm = float(np.exp(np.log(v).mean()))
    assert abs(gm - d[col]) < 1e-6, col
    return f"{gm:.2f} & [{v.quantile(.25):.2f}, {v.quantile(.75):.2f}]"
w("tab_speedup_decomposition.tex", HDR.format(src="report/fs_x2/x2_results.json, x2_speedup_decomposition.csv") + r"""\begin{table}
\caption{Decomposition of the CSFS runtime relative to SFS over the 17 development datasets: geometric mean and interquartile range (IQR) of the per-dataset runtime ratios. Each row adds one ingredient; values $<1$ mean faster. The NI margin with first-accept provides most of the speedup, blocks a small additional factor.}\label{tab:speedup_decomposition}
\centering\small
\begin{tabular}{@{}llrr@{}}
\toprule
Step & Change & Ratio (geo.\ mean) & IQR \\
\midrule
""" + f"""Singletons, margin 0 vs.\\ SFS & first-accept NI elimination & {gq('sing_m0/sfs')} \\\\
Singletons, margin 2\\% vs.\\ margin 0 & NI margin & {gq('sing_2%/sing_m0')} \\\\
Blocks vs.\\ singletons (margin 2\\%) & hierarchical blocks & {gq('hier_2%/sing_2%')} \\\\
\\midrule
CSFS vs.\\ SFS & total & {gq('hier_2%/sfs')} \\\\
\\bottomrule
\\end{{tabular}}

\\smallskip{{\\footnotesize Blocks vs.\\ singletons at 2\\%: speedup {fb['speedup']:.2f}$\\times$ (Wilcoxon on log-runtime $p={fb['log_runtime_wilcoxon_p']:.2f}$), mean $\\Delta$perf {fb['perf_mean_delta']:+.4f} ($p={fb['perf_wilcoxon_p']:.3f}$).}}
\\end{{table}}
""")

# 3b block strategies at the 2% margin (main text, Sec. 5.4): X2 factorial + mechanism counts
fx = x2["factorial"]; mt = x2["mechanism_totals"]
mech = pd.read_csv(f"{R}/fs_x2/x2_mechanism_runs.csv")
ms_ = mech.groupby("config")[["iterations", "feature_level_iterations", "multi_block_accepts", "features_removed_in_blocks"]].sum()
for col in ms_.columns:
    assert all(ms_.loc[a, col] == mt[col][a] for a in mt[col]), f"mechanism totals mismatch: {col}"
def holm(praw):
    """Holm step-down adjustment of a dict {name: raw p}."""
    out, run = {}, 0.0
    for i, k in enumerate(sorted(praw, key=praw.get)):
        run = max(run, min(1.0, (len(praw) - i) * praw[k])); out[k] = run
    return out
# Holm over the three block comparisons in the table, separately for runtime and quality
BLK_CMP = ["blocks_at_2pct (hier vs sing)", "random_vs_sing_at_2pct", "random_vs_hier_at_2pct"]
holm_rt = holm({k: fx[k]["log_runtime_wilcoxon_p"] for k in BLK_CMP})
holm_pf = holm({k: fx[k]["perf_wilcoxon_p"] for k in BLK_CMP})
print("Block strategies, Holm-adjusted p (runtime):", {k: round(v, 3) for k, v in holm_rt.items()},
      "(quality):", {k: round(v, 3) for k, v in holm_pf.items()})
def blk_row(label, arm, fkey):
    it, fl = ms_.loc[arm, "iterations"], ms_.loc[arm, "feature_level_iterations"]
    if fkey is None:
        cmp_ = r"\multicolumn{4}{c}{reference}"
    else:
        f_ = fx[fkey]
        cmp_ = (f"{f_['runtime_geomean_ratio']:.2f} & {pv(f_['log_runtime_wilcoxon_p'])} ({pv(holm_rt[fkey])}) & "
                f"{sgn(f_['perf_mean_delta'], 4)} & {pv(f_['perf_wilcoxon_p'])} ({pv(holm_pf[fkey])})")
    return (f"{label} & {cmp_} & {int(it):,} & {100 * fl / it:.0f}\\% & {int(ms_.loc[arm, 'multi_block_accepts'])} & "
            f"{int(ms_.loc[arm, 'features_removed_in_blocks']):,} \\\\").replace(",", "{,}")
rh = fx["random_vs_hier_at_2pct"]
w("tab_block_strategies.tex", HDR.format(src="report/fs_x2/x2_results.json, x2_mechanism_runs.csv") + r"""\begin{table}
\caption{Block strategies at the 2\% margin on the 17 development datasets. Runtime: geometric mean of the per-dataset runtime ratio relative to singletons ($<1$: faster), paired Wilcoxon test on the log ratio; $\Delta$score: mean per-dataset difference in the test score relative to singletons, paired Wilcoxon test. $p$: unadjusted, in parentheses Holm-adjusted over the three block comparisons (hierarchical and random vs.\ singletons, random vs.\ hierarchical), separately for runtime and $\Delta$score. Mechanism, summed over all runs: CSFS iterations; share of iterations in which no block passed the NI test, so that CSFS fell back to single features; accepted multi-feature blocks and the features they removed. Random vs.\ hierarchical blocks: runtime ratio """ + f"{rh['runtime_geomean_ratio']:.2f}" + r""" ($p""" + pveq(rh["log_runtime_wilcoxon_p"]) + r"""$, Holm """ + pv(holm_rt["random_vs_hier_at_2pct"]) + r"""), $\Delta$score """ + sgn(rh["perf_mean_delta"], 4) + r""" ($p""" + pveq(rh["perf_wilcoxon_p"]) + r"""$, Holm """ + pv(holm_pf["random_vs_hier_at_2pct"]) + r"""). Per dataset: Supplementary Table~\ref{tab:speedup_per_dataset}.}\label{tab:block_strategies}
\centering\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Runtime} & \multicolumn{2}{c}{$\Delta$score} & \multicolumn{4}{c}{Mechanism} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-9}
Blocks & Ratio & $p$ (Holm) & Mean & $p$ (Holm) & Iterations & No block passed & Blocks accepted & Features removed \\
\midrule
""" + "\n".join([blk_row("Singletons", "csfs_balanced_singletons", None),
                 blk_row("Hierarchical (CSFS)", "csfs_balanced", "blocks_at_2pct (hier vs sing)"),
                 blk_row("Random", "csfs_balanced_random", "random_vs_sing_at_2pct")]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 3c per-dataset speedup decomposition + block mechanism (appendix)
mds = mech[mech.config == "csfs_balanced"].groupby("dataset")[["iterations", "feature_level_iterations", "features_removed_in_blocks"]].sum()
nrun = mech[mech.config == "csfs_balanced"].groupby("dataset").size()
xdi = xd.set_index("dataset")
def ratio(x):   # two decimals; three below 0.01 so that tiny ratios (microsoft) do not print as 0.00
    return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
def sp_row(ds):
    r = xdi.loc[ds]
    return " & ".join([ds.replace("_", "\\_"), f"{int(n_feat[ds])}", f"{int(r.budget_k)}",
                       ratio(r['sing_m0/sfs']), ratio(r['sing_2%/sing_m0']), ratio(r['hier_2%/sing_2%']), ratio(r['hier_2%/sfs']),
                       f"{100 * mds.loc[ds, 'feature_level_iterations'] / mds.loc[ds, 'iterations']:.0f}\\%",
                       f"{mds.loc[ds, 'features_removed_in_blocks'] / nrun[ds]:.1f}"]) + " \\\\"
order_sp = [d_ for d_ in m.dataset if d_ in xdi.index]; assert len(order_sp) == 17
w("tab_speedup_per_dataset.tex", HDR.format(src="report/fs_x2/x2_speedup_decomposition.csv, x2_mechanism_runs.csv") + r"""\begin{table}
\caption{Per-dataset decomposition of the CSFS runtime relative to SFS (ratios of mean runtimes, $<1$: faster; columns as in Table~\ref{tab:speedup_decomposition}) and block mechanism of CSFS on the 17 development datasets. $p$: number of features; $k$: budget. No block passed: share of CSFS iterations in which no block passed the NI test; features in blocks: mean number of features per run removed as part of an accepted multi-feature block.}\label{tab:speedup_per_dataset}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & & & \multicolumn{4}{c}{Runtime ratio} & \multicolumn{2}{c}{CSFS block mechanism} \\
\cmidrule(lr){4-7}\cmidrule(l){8-9}
Dataset & $p$ & $k$ & First-accept & Margin & Blocks & Total & No block passed & Features in blocks \\
\midrule
""" + "\n".join(sp_row(ds) for ds in order_sp) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 3d clustering axes (Q1, appendix): one axis changed at a time vs. the Q1 reference configuration
q1v = pd.read_csv(f"{R}/fs_q1/q1_vs_anchor.csv").set_index("config")
q1runs = pd.read_csv(f"{R}/fs_q1/q1_runs.csv")
AXES = [("Algorithm", [("k-medoids", "kmed_pearson_g3"), ("community (threshold 0.7)", "community_et07"),
                       ("community (threshold 0.8)", "community_et08"), ("VarClus", "varclus_g3"),
                       ("feature importance", "featimp_g3"), ("random", "random_g3"), ("singletons", "singletons")]),
        ("Distance (hierarchical)", [("Spearman", "hier_spearman_avg_g3"), ("Kendall", "hier_kendall_avg_g3"),
                       ("mutual information", "hier_mi_avg_g3"), ("distance correlation", "hier_dcor_avg_g3"), ("SHAP", "hier_shap_avg_g3")]),
        ("Distance (k-medoids)", [("Spearman", "kmed_spearman_g3"), ("Kendall", "kmed_kendall_g3"),
                       ("mutual information", "kmed_mi_g3"), ("distance correlation", "kmed_dcor_g3"), ("SHAP", "kmed_shap_g3")]),
        ("Linkage", [("complete", "hier_pearson_complete_g3"), ("median", "hier_pearson_median_g3")]),
        ("Group size", [("$g=2$", "hier_pearson_avg_g2"), ("$g=5$", "hier_pearson_avg_g5")])]
used = [cfg for _, vs in AXES for _, cfg in vs]
assert set(used) <= set(q1v.index), "Q1: missing config"
assert (q1v.loc[used, "n_datasets"] == q1runs.dataset.nunique()).all()
min_p = q1v.loc[used, "wilcoxon_p"].min()
# seeds per dataset: synthetic datasets (ground truth, sel_f1 present) vs. real-world datasets
q1_syn = q1runs.groupby("dataset").sel_f1.apply(lambda s: s.notna().any())
q1_seeds = q1runs.groupby("dataset").seed.nunique()
n_seed_syn, n_seed_real = q1_seeds[q1_syn].unique(), q1_seeds[~q1_syn].unique()
assert len(n_seed_syn) == 1 and len(n_seed_real) == 1, "Q1: seed count not uniform within synthetic/real datasets"
q1_real = ", ".join(ds.replace("_", "\\_") for ds in q1_syn.index[~q1_syn.values])
q1_seed_txt = (f"{n_seed_syn[0]} seeds on the {int(q1_syn.sum())} synthetic and {n_seed_real[0]} on the "
               f"{int((~q1_syn).sum())} real datasets {q1_real}")
def q1_row(lbl, cfg):
    r = q1v.loc[cfg]
    return (f"\\quad {lbl} & {sgn(r.mean_diff, 4)} & {r.max_abs_diff:.3f} & {int(r.n_wins)}/{int(r.n_ties)}/{int(r.n_losses)} & "
            f"{r.wilcoxon_p:.2f} & {r.runtime_geomean_ratio:.2f} \\\\")
body = "\n".join(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{ax}}}}} \\\\\n" + "\n".join(q1_row(l_, c_) for l_, c_ in vs) for ax, vs in AXES)
w("tab_clustering_axes.tex", HDR.format(src="report/fs_q1/q1_vs_anchor.csv") + r"""\begin{table}
\caption{Clustering axes on """ + f"{q1runs.dataset.nunique()}" + r""" development datasets (""" + q1_seed_txt + r""", margin 0, moving anchor). Each row changes one axis of the reference configuration (hierarchical clustering, Pearson distance, average linkage, $g=3$). $\Delta$score: per-dataset difference in the test score relative to the reference, mean and maximum absolute value; W/T/L: datasets on which the variant is better/equal/worse; $p$: two-sided paired Wilcoxon signed-rank test, unadjusted (smallest $p=""" + f"{min_p:.2f}" + r"""$, so no comparison is significant even before adjustment); runtime: geometric mean of the per-dataset runtime ratio variant/reference.}\label{tab:clustering_axes}
\centering\footnotesize
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Variant & Mean $\Delta$score & Max $|\Delta|$ & W/T/L & $p$ & Runtime ratio \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 3e acceptance-rule variants per dataset (appendix, Sec. 5.5): margin x anchor
x3 = json.load(open(f"{R}/fs_x3/x3_results.json")); ob = x3["original_vs_best"]
q2r = pd.read_csv(f"{R}/fs_q2/q2_runs.csv"); x3r = pd.read_csv(f"{R}/fs_x3/x3_runs.csv"); q3r = pd.read_csv(f"{R}/fs_x3/q3_runs.csv")
arms = {"m0": (q2r, "csfs_quality"), "mov": (q3r, "csfs_balanced_moving"), "orig": (x3r, "csfs_balanced_anchor_original"),
        "best": (q2r, "csfs_balanced"), "m5": (q2r, "csfs_fast")}
ag = {k: f_[f_.config == cfg].groupby("dataset").agg(mu=("perf_lgbm_vs_all", "mean"), sd=("perf_lgbm_vs_all", "std"), rt=("runtime_s", "mean"))
      for k, (f_, cfg) in arms.items()}
q3best = q3r[q3r.config == "csfs_balanced_best"].groupby("dataset").runtime_s.mean()
d_ob = (ag["orig"].mu - ag["best"].mu).round(4)
assert np.allclose(d_ob.sort_index(), pd.Series(ob["per_dataset_perf_delta"]).sort_index(), atol=1e-4), "anchor table: original-best mismatch with x3_results.json"
assert np.allclose((ag["orig"].rt / ag["best"].rt).round(3).sort_index(), pd.Series(ob["per_dataset_runtime_ratio"]).sort_index(), atol=1e-3)
def cell(k, ds):
    a = ag[k]
    return f"{sgn(a.loc[ds, 'mu'], 3)} $\\pm$ {a.loc[ds, 'sd']:.3f}" if ds in a.index else "---"
def am_row(ds):
    mv = f"{ag['mov'].loc[ds, 'rt'] / q3best[ds]:.2f}" if ds in q3best.index else "---"
    return " & ".join([ds.replace("_", "\\_"), metric_name[metric_of[ds]]] + [cell(k, ds) for k in ("m0", "mov", "orig", "best", "m5")]
                      + [f"{ag['orig'].loc[ds, 'rt'] / ag['best'].loc[ds, 'rt']:.2f}", mv]) + " \\\\"
order_am = [d_ for d_ in m.dataset if d_ in ag["best"].index]; assert len(order_am) == 17
w("tab_anchor_margin_per_dataset.tex", HDR.format(src="report/fs_q2/q2_runs.csv, report/fs_x3/{x3_runs,q3_runs}.csv, x3_results.json") + r"""\begin{table}
\caption{Acceptance-rule variants of CSFS on the 17 development datasets: NI margin (0\%, 2\%, 5\%) and anchor (moving: previous set; original: full set; best: high-water mark). $\Delta$: test score of the selected set minus that of the all-features model, mean $\pm$ standard deviation over seeds; the 2\% moving-anchor arm was run on five datasets only; the 5\% variant additionally uses the cluster-collapse tier. Runtime: ratio of mean selection times, original/best (all datasets) and moving/best (five datasets, best-anchor runs of the same study). Original vs.\ best over all datasets: mean $\Delta$ difference """ + sgn(ob["perf_mean_delta"], 4) + r""", """ + f"{ob['perf_n_a_better']}/{ob['perf_n_equal']}/{ob['n'] - ob['perf_n_a_better'] - ob['perf_n_equal']}" + r""" datasets better/equal/worse with the original anchor (paired Wilcoxon $p""" + pveq(ob["perf_wilcoxon_p"]) + r"""$); runtime ratio """ + f"{ob['runtime_geomean_ratio']:.2f}" + r""" (geometric mean, $p""" + pveq(ob["log_runtime_wilcoxon_p"]) + r"""$); identical selections in """ + f"{100 * x3['identical_selection']['share']:.0f}" + r"""\% of the runs.}\label{tab:anchor_margin_per_dataset}
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
 & & \multicolumn{5}{c}{$\Delta$ (margin, anchor)} & \multicolumn{2}{c}{Runtime ratio} \\
\cmidrule(lr){3-7}\cmidrule(l){8-9}
Dataset & Metric & 0\%, moving & 2\%, moving & 2\%, original & 2\%, best (CSFS) & 5\%, moving & orig./best & moving/best \\
\midrule
""" + "\n".join(am_row(ds) for ds in order_am) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 3f adaptive stopping (CSFS-auto) on the development suite (appendix, Sec. 5.6)
ad = pd.read_csv(f"{R}/fs_budget/budget_adaptive_runs.csv")
assert set(ad.config) == {"csfs_balanced_adaptive"}
adg = ad.groupby("dataset").agg(n=("n_selected", "mean"), nsd=("n_selected", "std"), mu=("perf_vs_all", "mean"),
                                sd=("perf_vs_all", "std"), seeds=("seed", "nunique"))
assert (adg.seeds == 3).all() and len(adg) == 17, "adaptive: expected 17 datasets x 3 seeds"
fx_ = ag["best"]  # fixed-budget CSFS (Q2, 25% budget), from 3e
k25 = q2r[q2r.config == "csfs_balanced"].groupby("dataset").n_features.first()
n_within_auto = int((adg.mu >= -delta).sum())
def ad_row(ds):
    r = adg.loc[ds]
    auto = f"{sgn(r.mu, 3)}" if r.mu >= -delta else f"\\textbf{{{sgn(r.mu, 3)}}}"
    return " & ".join([ds.replace("_", "\\_"), metric_name[metric_of[ds]], f"{int(n_feat[ds])}", f"{int(k25[ds])}",
                       f"{sgn(fx_.loc[ds, 'mu'], 3)} $\\pm$ {fx_.loc[ds, 'sd']:.3f}",
                       f"{r.n:.1f} $\\pm$ {r.nsd:.1f}", f"{auto} $\\pm$ {r.sd:.3f}"]) + " \\\\"
w("tab_adaptive_dev.tex", HDR.format(src="report/fs_budget/budget_adaptive_runs.csv, report/fs_q2/q2_runs.csv") + r"""\begin{table}
\caption{Adaptive stopping (CSFS-auto) on the 17 development datasets compared with fixed-budget CSFS at 25\% of the features (synthetic datasets: number of informative groups). CSFS-auto: 3 seeds; fixed budget: the seeds of Table~\ref{tab:ni_vs_sfs} (five, or three on the large datasets). $p$: number of features; $k$: fixed budget. $\Delta$: test score of the selected set minus that of the all-features model, mean $\pm$ standard deviation over seeds; features: number selected by CSFS-auto, mean $\pm$ standard deviation over seeds. Bold: more than $\delta=""" + f"{delta:g}" + r"""$ below all features. CSFS-auto stays within $\delta$ on """ + f"{n_within_auto}/{len(adg)}" + r""" datasets.}\label{tab:adaptive_dev}
\centering\footnotesize
\begin{tabular}{@{}llrrrrr@{}}
\toprule
 & & & \multicolumn{2}{c}{Fixed budget (CSFS)} & \multicolumn{2}{c}{Adaptive (CSFS-auto)} \\
\cmidrule(lr){4-5}\cmidrule(l){6-7}
Dataset & Metric & $p$ & $k$ & $\Delta$ & Features & $\Delta$ \\
\midrule
""" + "\n".join(ad_row(ds) for ds in order_am) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 4 confirmatory hypotheses (+ IQR over datasets)
c = json.load(open(f"{R}/fs_confirmatory/confirmatory_hypotheses.json"))
H1, H2, H3, H4 = c["H1"], c["H2"], c["H3"], c["H4"]
d1 = pd.Series(H1["per_dataset_diff"])
assert abs(d1.median() - H1["median_diff"]) < 1e-9
prt = pd.read_csv(f"{R}/fs_confirmatory/confirmatory_pivot_runtime.csv").set_index("dataset")
rr = prt.csfs_balanced / prt.sfs_backward
assert abs(np.exp(np.log(rr).mean()) - H2["geomean_ratio"]) < 1e-6
yn = lambda b: "holds" if b else "\\textbf{fails}"
S2 = c["secondary_singletons"]
nem = H3["vs_baselines"]; cd3 = H3["cd"]
assert set(nem) == {"filter_fvalue", "filter_mutinfo", "mrmr", "boruta", "powershap", "stability"}
sig = [names[b] for b in nem if nem[b]["nemenyi_significant"]]
nsig_filters = [names[b] for b in ("filter_fvalue", "filter_mutinfo") if not nem[b]["nemenyi_significant"]]
assert H3["holds_direction_all"] == all(v["csfs_ranks_better"] for v in nem.values())
h3_ev = (f"Friedman $p{pveq(H3['friedman_p'])}$, CD $={cd3:.2f}$; CSFS ranks above all six baselines "
         f"({'direction holds' if H3['holds_direction_all'] else 'direction fails'}); Nemenyi-significant vs.\\ "
         + ", ".join(sig) + "; not vs.\\ " + ", ".join(nsig_filters)
         + f" (rank gap {nem['filter_mutinfo']['rank_gap']:.2f})")
w("tab_confirmatory_hypotheses.tex", HDR.format(src="report/fs_confirmatory/confirmatory_hypotheses.json, confirmatory_pivot_runtime.csv") + r"""\begin{table}
\caption{Outcomes of the pre-specified hypotheses (decision rules in Section~\ref{sec:setup:hypotheses}) and of the pre-specified secondary analysis on the """ + f"{H1['n_datasets']}" + r""" held-out OpenML-CTR23 datasets. $d$: per-dataset difference in $\Delta R^2$, CSFS $-$ SFS; brackets: interquartile range over datasets. Per-dataset values: Supplementary Table~\ref{tab:confirmatory_per_dataset}; ranks: Fig.~\ref{fig:bench:confirmatory}.}\label{tab:confirmatory}
\centering\small
\begin{tabular}{@{}p{0.27\linewidth}p{0.57\linewidth}l@{}}
\toprule
Hypothesis & Evidence & Outcome \\
\midrule
""" + f"""H1 (non-inferior to SFS) & median $d={sgn(H1['median_diff'],3)}$ [{sgn(d1.quantile(.25),4)}, {sgn(d1.quantile(.75),4)}], {H1['n_within_delta']}/{H1['n_datasets']} datasets within $\\delta$, Wilcoxon $p{pveq(H1['p_value'])}$ & {yn(H1['holds'])} \\\\
H2 (cheaper than SFS) & geometric-mean runtime ratio CSFS/SFS {H2['geomean_ratio']:.2f} [{rr.quantile(.25):.2f}, {rr.quantile(.75):.2f}] ({H2['speedup']:.1f}$\\times$ faster) & {yn(H2['holds'])} \\\\
H3 (better than baselines) & {h3_ev} & {yn(H3['holds'])} \\\\
H4 (adaptive stopping safe) & CSFS-auto within $\\delta$ of all features on {H4['n_within_delta']}/{H4['n_datasets']} datasets ({100*H4['share_within_delta']:.0f}\\%) & {yn(H4['holds'])} \\\\
\\midrule
Secondary (blocks vs.\\ singletons) & median $\\Delta R^2$ difference {sgn(S2['perf_median_diff'],4)} (Wilcoxon $p{pveq(S2['perf_wilcoxon_p'])}$); runtime ratio blocks/singletons {S2['runtime_geomean_ratio']:.2f} (log-runtime Wilcoxon $p{pveq(S2['log_runtime_wilcoxon_p'])}$) & --- \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

# 4b per-dataset confirmatory results (appendix; evidence for H1, H2, H4)
cr = pd.read_csv(f"{R}/fs_confirmatory/confirmatory_runs.csv")
cg = cr.groupby(["dataset", "config"]).agg(perf=("perf_lgbm_vs_all", "mean"), sd=("perf_lgbm_vs_all", "std"),
                                           rt=("runtime_s", "mean"), nsel=("n_selected", "mean"),
                                           k=("n_features", "first"), n=("seed", "nunique"))
assert (cg.n == 3).all(), "confirmatory: expected 3 seeds per cell"
cpv = cg.perf.unstack(); crt = cg.rt.unstack()
assert np.allclose((cpv.csfs_balanced - cpv.sfs_backward)[d1.index], d1), "confirmatory: d mismatch with H1"
assert np.allclose(cpv.csfs_balanced_adaptive[d1.index], pd.Series(H4["per_dataset_vs_all"])[d1.index]), "confirmatory: H4 mismatch"
assert np.allclose((crt.csfs_balanced / crt.sfs_backward)[d1.index], rr[d1.index]), "confirmatory: runtime mismatch"
cmeta = pd.read_csv(f"{P}/confirmatory_meta_features.csv").set_index("dataset")
def cf_row(ds):
    g_ = lambda cfg, col: cg.loc[(ds, cfg), col]
    d_ = g_("csfs_balanced", "perf") - g_("sfs_backward", "perf")
    auto = g_("csfs_balanced_adaptive", "perf")
    return " & ".join([
        ds.removeprefix("ctr23_").replace("_", "\\_"), f"{int(cmeta.loc[ds, 'n_features'])}", f"{int(g_('csfs_balanced', 'k'))}",
        f"{sgn(g_('csfs_balanced','perf'),3)} $\\pm$ {g_('csfs_balanced','sd'):.3f}",
        f"{sgn(g_('sfs_backward','perf'),3)} $\\pm$ {g_('sfs_backward','sd'):.3f}",
        sgn(d_, 3) if d_ >= -c["delta"] else f"\\textbf{{{sgn(d_, 3)}}}",
        secs(g_("csfs_balanced", "rt")), secs(g_("sfs_backward", "rt")),
        f"{g_('sfs_backward','rt') / g_('csfs_balanced','rt'):.1f}$\\times$",
        (f"{sgn(auto,3)}" if auto >= -c["delta"] else f"\\textbf{{{sgn(auto,3)}}}") + f" $\\pm$ {g_('csfs_balanced_adaptive','sd'):.3f}",
        f"{g_('csfs_balanced_adaptive','nsel'):.1f}"]) + " \\\\"
order_c = [d_ for d_ in cmeta.index if d_ in d1.index]
assert len(order_c) == 12
w("tab_confirmatory_per_dataset.tex", HDR.format(src="report/fs_confirmatory/confirmatory_runs.csv, confirmatory_hypotheses.json") + r"""\begin{table}
\caption{Per-dataset results on the 12 held-out OpenML-CTR23 datasets (3 seeds). $p$: number of features; $k$: budget (25\%). $\Delta$: test $R^2$ of the selected set minus that of the all-features model (LightGBM), mean $\pm$ standard deviation over seeds; $d$: CSFS $-$ SFS; runtime: mean selection time in seconds; speedup: SFS/CSFS runtime. CSFS-auto: adaptive stopping, $\Delta$ and mean number of selected features. Bold: more than $\delta=""" + f"{c['delta']:g}" + r"""$ below SFS ($d$) or below all features (CSFS-auto). Summary tests: Table~\ref{tab:confirmatory}.}\label{tab:confirmatory_per_dataset}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & & & \multicolumn{3}{c}{Quality (H1)} & \multicolumn{3}{c}{Runtime (H2)} & \multicolumn{2}{c}{CSFS-auto (H4)} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}
Dataset & $p$ & $k$ & $\Delta$ CSFS & $\Delta$ SFS & $d$ & CSFS (s) & SFS (s) & Speedup & $\Delta$ & Features \\
\midrule
""" + "\n".join(cf_row(ds) for ds in order_c) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- renewables: per-run data (paper view) ------------------------------------------------
runs = pd.read_csv(f"{R}/renewables_paper/runs.csv"); runs = runs[runs.complete]
KEY = ["domain", "asset", "fs_type", "seed"]
re1 = runs[runs.re == "re1"]
ref1 = re1[re1.method == "allfeat"].set_index(KEY).rmse_median
CELL = {("wind","forecast_available"):"\\scen{Wind}{WD}", ("wind","digital_twin"):"\\scen{Wind}{DT}", ("pv","forecast_available"):"\\scen{PV}{WD}", ("pv","digital_twin"):"\\scen{PV}{DT}"}

# 5 fixed-budget relative RMSE (RE1): mean +- SD over assets x seeds
o = re1[re1.method != "allfeat"].copy()
o["rel"] = o.rmse_median / o.set_index(KEY).index.map(ref1).values - 1
agg = o.groupby(["domain","fs_type","method"]).rel.agg(["mean","std"])
a = pd.read_csv(f"{R}/renewables_paper/a1_rel_rmse_summary.csv").set_index(["domain","fs_type","method"])
assert np.allclose(agg.loc[a.index,"mean"], a.rel_rmse_mean) and np.allclose(agg.loc[a.index,"std"], a.rel_rmse_std), "RE1 mismatch"
cells = list(CELL)
# Unit of all renewables tests: the asset-scenario pair (site-task). The three seeds of a pair use the same
# data and often select the same features, so they are not independent; each paired difference is first
# averaged over the seeds. Medians and IQRs stay descriptive over the runs.
PAIR = ["domain", "asset", "fs_type"]
def pair_mean(s): return s.groupby(level=PAIR).mean()
def p_cells(praw, adj_fmt=" ({})"):
    """Per-cell p-values of one comparison: unadjusted, Holm over the four cells in parentheses
    (shown only if an unadjusted p is below 0.05, as in Section 4)."""
    adj, show = holm(praw), min(praw.values()) < 0.05
    return {k: f"${pv(v)}$" + (adj_fmt.format(f"${pv(adj[k])}$") if show else "") for k, v in praw.items()}
order = ["csfs-balanced","csfs-quality","csfs-fast","sfs-backward","mrmr","boruta","powershap","stability","mutual_info","f_value"]
mn = {"csfs-balanced":"CSFS","csfs-quality":"CSFS (margin 0\\%)","csfs-fast":"CSFS (margin 5\\%)","sfs-backward":"SFS","mrmr":"mRMR","boruta":"Boruta","powershap":"PowerSHAP","stability":"Stability sel.","mutual_info":"Filter (MI)","f_value":"Filter (F-value)"}
rows = "\n".join(mn[m] + " & " + " & ".join(pm(agg.loc[(d_,f_,m),"mean"], agg.loc[(d_,f_,m),"std"]) for d_,f_ in cells) + " \\\\" for m in order)
w("tab_re_fixed_budget.tex", HDR.format(src="report/renewables_paper/runs.csv (checked against a1_rel_rmse_summary.csv)") + r"""\begin{table}
\caption{Fixed 25\% feature budget on the renewable assets: relative test RMSE vs.\ the all-features model in \% (negative = better), mean $\pm$ standard deviation over assets and seeds (wind: 4 turbines, PV: 10 stations; 3 seeds each), LightGBM. WD: weather-driven; DT: digital twin.}\label{tab:re_fixed_budget}
\centering\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
Method & """ + " & ".join(CELL[c] for c in cells) + r""" \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 5b appendix: fixed-budget CSFS gap to SFS vs. uncertified (fallback) removals, per RE1 run
from scipy.stats import spearmanr
fbg = pd.read_csv(f"{R}/renewables_avail/re1_csfs_fallback_vs_gap.csv", dtype={"asset": str})
fbj = json.load(open(f"{R}/renewables_avail/avail_filter_results.json"))["F1_F2_re1_all_cells"]
assert len(fbg) == 84, "fallback table: expected 84 RE1 runs"
def fb_rho(g_):   # Spearman over the seed-averaged site-tasks
    gp = g_.groupby(PAIR)[["removed_uncertified", "gap"]].mean()
    return spearmanr(gp.removed_uncertified, gp.gap), len(gp)
def fb_row(lab, g_, pstr):
    r_, n_ = fb_rho(g_)
    return (f"{lab} & {len(g_)} & {cnt(g_.removed.median())} & {cnt(g_.removed_uncertified.median())} & "
            f"{100*g_.removed_uncertified.sum()/g_.removed.sum():.0f}\\% & {miqr(g_.gap)} & "
            f"{sgn(r_.statistic, 2)} & {pstr} \\\\")
fb_cells = {c: fbg[(fbg.domain == c[0]) & (fbg.fs_type == c[1])] for c in cells}
fb_p = p_cells({c: fb_rho(g_)[0].pvalue for c, g_ in fb_cells.items()})
rows = [fb_row(CELL[c], g_, fb_p[c]) for c, g_ in fb_cells.items()]
# cross-check of the stored run-level value; the table reports the site-task level
assert np.isclose(spearmanr(fbg.removed_uncertified, fbg.gap).statistic, fbj["spearman_gap_removed_uncertified"]["rho"]), "fallback rho mismatch"
rows += ["\\midrule", fb_row("All", fbg, f"${pv(fb_rho(fbg)[0].pvalue)}$")]
bins = pd.cut(fbg.uncertified_share, [-0.01, 0.25, 0.5, 1.0], labels=["$\\leq$25\\%", "25--50\\%", "$>$50\\%"])
brow = []
for lab, g_ in fbg.groupby(bins, observed=True):
    assert np.isclose(g_.gap.median(), list(fbj["gap_by_uncertified_share"].values())[len(brow)]["median"]), "bin mismatch"
    brow.append(f"Uncertified share {lab} & {len(g_)} & {cnt(g_.removed.median())} & {cnt(g_.removed_uncertified.median())} & & {miqr(g_.gap)} & & \\\\")
w("tab_app_re_fallback.tex", HDR.format(src="report/renewables_avail/re1_csfs_fallback_vs_gap.csv (checked against avail_filter_results.json)") + r"""\begin{table}
\caption{Fixed-budget \ac{CSFS} on the renewable assets: features removed without a certificate (fallback removals of the best candidate when no candidate passes the \ac{NI} test) and the gap to \ac{SFS}, $\mathrm{RMSE}_{\text{CSFS}}/\mathrm{RMSE}_{\text{SFS}}-1$ in \% (positive = \ac{CSFS} worse), per run (asset $\times$ seed). Removed and uncertified: median number of features per run; share: uncertified features over all removed features; gap: median [interquartile range]; $\rho$: Spearman correlation between the number of uncertified features and the gap over the site-tasks (both averaged over the seeds; 4 per wind cell, 10 per \ac{PV} cell, 28 in all), with its $p$-value (in parentheses: Holm-adjusted over the four cells). Counts are in features, whereas Table~\ref{tab:re_ledger} counts removal steps.}\label{tab:app:re_fallback}
\centering\footnotesize
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & Runs & Removed & Uncertified & Share & Gap to SFS [\%] & $\rho$ & $p$ \\
\midrule
""" + "\n".join(rows) + "\n\\midrule\n" + "\n".join(brow) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 5c appendix: fixed-budget selection frequencies on wind wd (availability-filtered), all methods
sf = pd.read_csv(f"{R}/renewables_paper/a2_selection_freq_wind_forecast_available.csv").set_index("feature")
sf = sf[order]
assert np.allclose(sf.sum(), 4), "wind wd budget is 4 features per run"
sf = sf.loc[sf.max(axis=1) > 0].sort_values(order[::-1][:2] + ["sfs-backward"], ascending=False)
abbr = {"csfs-balanced":"CSFS","csfs-quality":"CSFS (0\\%)","csfs-fast":"CSFS (5\\%)","sfs-backward":"SFS","mrmr":"mRMR","boruta":"Boruta","powershap":"PowerSHAP","stability":"Stability sel.","mutual_info":"Filter (MI)","f_value":"Filter (F-value)"}
rows = "\n".join(f"{ft} & " + " & ".join(f"{100*v:.0f}" if v > 0 else "--" for v in sf.loc[ft]) + " \\\\" for ft in sf.index)
w("tab_app_re_wind_selection.tex", HDR.format(src="report/renewables_paper/a2_selection_freq_wind_forecast_available.csv") + r"""\begin{table}
\caption{Selection frequency in \% of each wind feature at the fixed budget of 4 of 15 features, weather-driven scenario with availability filter, over 12 runs (4 turbines $\times$ 3 seeds) per method; -- = never selected. Features that no method selects are omitted. Ambient Wind Speed is the wind speed measured by the turbine (\ac{SCADA}); Wind Speed~1 and~2 are the two met-mast anemometers at 80~m and 77~m.}\label{tab:app:re_wind_selection}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l""" + "r" * len(order) + r"""@{}}
\toprule
Feature & """ + " & ".join(f"\\rotatebox{{90}}{{{abbr[m]}}}" for m in order) + r""" \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 6 CSFS-auto claims: medians with IQR over paired runs
cl = pd.read_csv(f"{R}/renewables_paper/claims_csfs_auto.csv")
cl_json = json.load(open(f"{R}/renewables_paper/claims_csfs_auto.json"))
A = runs[(runs.re == "re4") & (runs.method == "csfs-balanced-adaptive")].set_index(KEY)
F = re1[re1.method == "allfeat"].set_index(KEY)
Sf = re1[re1.method == "sfs-backward"].set_index(KEY)
def paired(B, sel):
    Aa, Bb = A[sel(A)], B[sel(B)]
    idx = Aa.index.intersection(Bb.index)
    return Aa.loc[idx], Bb.loc[idx]
sels = {"all": lambda d: d.index.get_level_values("domain") != ""}
for (dom, ft), lab in CELL.items():
    k = f"{dom}_{'fa' if ft=='forecast_available' else 'dt'}"
    sels[k] = (lambda dom, ft: lambda d: (d.index.get_level_values("domain") == dom) & (d.index.get_level_values("fs_type") == ft))(dom, ft)
cn = {"all":"All","wind_fa":"\\scen{Wind}{WD}","wind_dt":"\\scen{Wind}{DT}","pv_fa":"\\scen{PV}{WD}","pv_dt":"\\scen{PV}{DT}"}
rows, ca = [], {}
for cell in cn:
    s_ = cl[cl.cell == cell].set_index("comparison")
    va, vs = s_.loc["csfs_auto_vs_all_features"], s_.loc["csfs_auto_vs_sfs"]
    a1_, f1_ = paired(F, sels[cell]); rel_all = a1_.rmse_median / f1_.rmse_median - 1
    a2_, s2_ = paired(Sf, sels[cell]); rel_sfs = a2_.rmse_median / s2_.rmse_median - 1
    assert len(rel_all) == va.n and abs(rel_all.median() - va.rel_rmse_median) < 1e-4, cell
    assert abs(rel_sfs.median() - vs.rel_rmse_median) < 1e-4, cell
    assert abs(a1_.n_selected.median() - va.n_selected_a_median) < 1e-9, cell
    # the cost ratio and the run-level p-values are cross-checked against the stored claims;
    # the table reports p-values over the seed-averaged site-tasks
    cost = s2_.fs_runtime.sum() / a2_.fs_runtime.sum()
    cj = cl_json["cells"][cell]  # full-precision cross-check (the CSV is rounded to 4 decimals)
    assert np.isclose(wilcoxon(rel_all).pvalue, cj["csfs_auto_vs_all_features"]["wilcoxon_p"], rtol=1e-6), cell
    assert np.isclose(wilcoxon(rel_sfs).pvalue, cj["csfs_auto_vs_sfs"]["wilcoxon_p"], rtol=1e-6), cell
    assert np.isclose(cost, cj["csfs_auto_vs_sfs"]["runtime_ratio_b_over_a_total"], rtol=1e-6), cell
    ca[cell] = dict(n=int(va.n), kept=cnt_iqr(a1_.n_selected), rel_all=rel_all, rel_sfs=rel_sfs, cost=cost,
                    p_all=wilcoxon(pair_mean(rel_all)).pvalue, p_sfs=wilcoxon(pair_mean(rel_sfs)).pvalue)
cells_ca = [c for c in cn if c != "all"]
pa = p_cells({c: ca[c]["p_all"] for c in cells_ca}); pa["all"] = f"${pv(ca['all']['p_all'])}$"
ps = p_cells({c: ca[c]["p_sfs"] for c in cells_ca}); ps["all"] = f"${pv(ca['all']['p_sfs'])}$"
for cell, d in ca.items():
    rows.append(f"{cn[cell]} & {d['n']} & {d['kept']} & {miqr(d['rel_all'])} & {pa[cell]} & {miqr(d['rel_sfs'])} & {ps[cell]} & {d['cost']:.1f}$\\times$ \\\\")
    if cell == "all": rows.append("\\midrule")
w("tab_re_csfs_auto.tex", HDR.format(src="report/renewables_paper/runs.csv (checked against claims_csfs_auto.{csv,json})") + r"""\begin{table}
\caption{CSFS with adaptive stopping (CSFS-auto) on the 14 renewable assets: number of kept features and relative test RMSE in \% vs.\ all features and vs.\ SFS (fixed 25\% budget), each as median [interquartile range] over paired runs (assets $\times$ seeds), computed on all test rows of each scenario (\scen{Wind}{WD}: the availability-filtered test rows); paired Wilcoxon $p$-values over the site-tasks, i.e., on the differences averaged over the three seeds (28 in all; 4 per wind cell, where $p$ cannot fall below 0.125; 10 per PV cell); total selection-cost ratio SFS/CSFS-auto.}\label{tab:re_csfs_auto}
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & & & \multicolumn{2}{c}{vs.\ all features} & \multicolumn{2}{c}{vs.\ SFS} & Cost \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Cell & Runs & Kept & $\Delta$RMSE [\%] & $p$ & $\Delta$RMSE [\%] & $p$ & SFS/CSFS \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 6b appendix: CSFS-auto, validation vs. test (post-selection optimism)
vc = pd.read_csv(f"{R}/renewables_paper/valcheck_csfs_auto_runs.csv", dtype={"asset": str})
vj = json.load(open(f"{R}/renewables_paper/valcheck_csfs_auto.json"))["cells"]
# test side on rmse_median, as in tab_re_csfs_auto (the stored valcheck uses rmse_mean)
vc = vc.set_index(KEY)
vc["test_rel"] = (A.rmse_median / F.rmse_median - 1).reindex(vc.index)
vc = vc.reset_index()
assert vc.test_rel.notna().all()
vrows, vp = {}, {}
for cell in cn:
    g_ = vc if cell == "all" else vc[(vc.domain == cell.split("_")[0]) & (vc.fs_type == ("forecast_available" if cell.endswith("fa") else "digital_twin"))]
    j_ = vj[cell]
    assert len(g_) == j_["n"] and np.isclose(g_.val_rel.median(), j_["val_rel_median"]), f"valcheck mismatch {cell}"
    assert abs(g_.test_rel.median() - cl[(cl.cell == cell) & (cl.comparison == "csfs_auto_vs_all_features")].rel_rmse_median.iloc[0]) < 1e-4, f"valcheck test mismatch {cell}"
    vp[cell] = wilcoxon(pair_mean(g_.set_index(KEY).test_rel - g_.set_index(KEY).val_rel), alternative="greater").pvalue
    vrows[cell] = f"{cn[cell]} & {len(g_)} & {miqr(g_.val_rel)} & {(g_.val_rel > 0.02).sum()} & {miqr(g_.test_rel)} & {(g_.test_rel > g_.val_rel).sum()} & {{p}} & {sgn(spearmanr(g_.val_rel, g_.test_rel).statistic, 2)} \\\\"
vps = p_cells({c: vp[c] for c in cn if c != "all"}); vps["all"] = f"${pv(vp['all'])}$"
rows = []
for cell in cn:
    rows.append(vrows[cell].replace("{p}", vps[cell]))
    if cell == "all": rows.append("\\midrule")
w("tab_app_re_valcheck.tex", HDR.format(src="report/renewables_paper/valcheck_csfs_auto_runs.csv (checked against valcheck_csfs_auto.json)") + r"""\begin{table}
\caption{CSFS-auto on the renewable assets: relative \ac{RMSE} of the final feature set vs.\ all features in \% on the validation data used during selection and on the test data, median [interquartile range] over runs (assets $\times$ seeds). $>$2\%: runs whose final set is more than the 2\% \ac{NI} margin worse on validation. Test $>$ val.: runs with a larger relative \ac{RMSE} on test than on validation; $p$: one-sided paired Wilcoxon test over the site-tasks (test minus validation, averaged over the three seeds; in parentheses: Holm-adjusted over the four cells); $\rho$: Spearman correlation between the validation and the test value over the runs (descriptive).}\label{tab:app:re_valcheck}
\centering\footnotesize
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Cell & Runs & Validation [\%] & $>$2\% & Test [\%] & Test $>$ val. & $p$ & $\rho$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 7 X6 literature feature sets: RMSE mean +- SD over assets x seeds; relative column median [IQR]
x6 = json.load(open(f"{R}/x6/x6_results.json"))
xl = pd.read_csv(f"{R}/x6/x6_long.csv")
cn6 = [("wind_fa","\\scen{Wind}{WD} [kW]"),("wind_dt","\\scen{Wind}{DT}$^\\dagger$ [kW]"),("pv_fa","\\scen{PV}{WD} [MW]"),("pv_dt","\\scen{PV}{DT} [MW]")]
def x6cell(k, arm):
    v = xl[(xl.cell == k) & (xl.arm == arm)]
    assert abs(v.rmse.mean() - x6[k]["rmse_mean"][arm]) < 1e-3, (k, arm)
    dd = 1 if k.startswith("wind") else 2
    return f"{v.rmse.mean():.{dd}f} $\\pm$ {v.rmse.std():.{dd}f} ({cnt(x6[k]['n_selected_median'][arm])})"
def x6relp(k, arm):
    piv = xl[xl.cell == k].pivot_table(index=["asset","seed"], columns="arm", values="rmse")
    rel = piv[arm] / piv.lit_typical - 1
    key = f"{arm}_vs_lit_typical"
    assert abs(rel.median() - x6[k][key]["median"]) < 1e-4, (k, arm)
    assert np.isclose(wilcoxon(rel).pvalue, x6[k][key]["wilcoxon_p"], rtol=1e-6), (k, arm)  # run-level cross-check
    return rel, wilcoxon(rel.groupby(level="asset").mean()).pvalue   # test over the seed-averaged assets
x6r = {(k, m): x6relp(k, m) for k, _ in cn6 for m in ["csfs_auto", "all_features"]}
x6p = {m: p_cells({k: x6r[(k, m)][1] for k, _ in cn6}, adj_fmt="; Holm {}") for m in ["csfs_auto", "all_features"]}
def x6rel(k, arm="all_features"): return f"{miqr(x6r[(k, arm)][0])} ({x6p[arm][k]})"
rows = "\n".join(f"{lab} & " + " & ".join(x6cell(k, m) for m in ["lit_minimal","lit_typical","csfs_auto","all_features"]) + f" & {x6rel(k, 'csfs_auto')} & {x6rel(k)} \\\\" for k, lab in cn6)
x6_all = {m: pd.concat([x6r[(k, m)][0].groupby(level="asset").mean() for k, _ in cn6]) for m in ["csfs_auto", "all_features"]}
print("X6 over all 28 site-tasks, Wilcoxon p:", {m: round(wilcoxon(v).pvalue, 5) for m, v in x6_all.items()})
w("tab_re_literature_sets.tex", HDR.format(src="report/x6/x6_long.csv (checked against x6_results.json)") + r"""\begin{table}
\caption{Unexplored potential: test RMSE (mean $\pm$ standard deviation over assets and seeds; median number of features in parentheses) of literature-standard feature sets vs.\ CSFS-auto and all available features. Last two columns: relative RMSE of CSFS-auto and of all features vs.\ the literature-typical set in \%, median [interquartile range] over paired runs, with the two-sided Wilcoxon $p$ over the assets, i.e., on the differences averaged over the three seeds (4 turbines, where $p$ cannot fall below 0.125; 10 PV stations), and the $p$-value Holm-adjusted over the four cells where an unadjusted $p$ is below 0.05. The standard deviations mainly reflect differences between assets (e.g., installed PV capacity). $^\dagger$\scen{Wind}{DT} is evaluated on the available-only test rows (Section~\ref{sec:setup:preprocessing}), on which the wind literature sets are evaluated as well.}\label{tab:re_literature_sets}
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{Test RMSE} & \multicolumn{2}{c}{vs.\ Lit.\ typical [\%]} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
Cell & Lit.\ minimal & Lit.\ typical & CSFS-auto & All features & CSFS-auto & All features \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# 7b appendix (X8): certified CSFS-auto removals and blade-pitch keep rates
x8 = json.load(open(f"{R}/x8/x8_results.json"))
xr = pd.read_csv(f"{R}/x8/x8_certified_removals.csv")
CELL8 = [("wind_forecast_available","\\scen{Wind}{WD}"),("wind_digital_twin","\\scen{Wind}{DT}"),("pv_forecast_available","\\scen{PV}{WD}"),("pv_digital_twin","\\scen{PV}{DT}")]
rows = []
for ck, lab in CELL8:
    j_ = x8["2_certified"][ck]; nr = x8["1_selection"][ck]["n_runs"]
    assert j_["all_passed"], ck
    f_ = xr[(xr.cell == ck) & (xr.removed_share >= 0.5)].sort_values(["removed_share", "feature"], ascending=[False, True])
    assert set(f_.feature) == set(j_["removed_in_ge_half_of_runs"]), ck
    rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{lab}}} ({nr} runs, {j_['n_removals']} certified removals, {j_['multi_feature_blocks']} of them multi-feature blocks)}} \\\\")
    for r_ in f_.itertuples():
        rows.append(f"\\quad {r_.feature} & {r_.n_runs_removed}/{nr} & {sgn(100*r_.median_cost)} & {sgn(100*r_.max_cost)} \\\\")
    tb = list(j_["top_blocks"].items())
    show = tb[:2] + [max(tb, key=lambda kv: len(kv[0].split("|")))]
    show = list(dict(show).items())   # drop the largest block if it is already among the top two
    for blk, n_ in show:
        feats = blk.split("|")
        rows.append(f"\\quad Block: {', '.join(feats)} & {n_}$\\times$ & & \\\\")
rows = "\n".join(rows)
w("tab_app_re_certified.tex", HDR.format(src="report/x8/x8_certified_removals.csv and x8_results.json") + r"""\begin{table}
\caption{Certified removals of CSFS-auto on the renewable assets. Per cell: features removed in at least half of the runs, with the number of runs and the median and maximum certified validation cost ($-\mathrm{LB}/\mathrm{RMSE}_{\text{base}}$ at 95\% confidence, in \% of the baseline \ac{RMSE}; negative = certified improvement), and the two most frequent multi-feature blocks plus the largest of the five most frequent ones, with the number of times they were removed as a whole.}\label{tab:app:re_certified}
\centering\footnotesize
\begin{tabular}{@{}p{0.62\linewidth}rrr@{}}
\toprule
Feature & Runs & Median cost [\%] & Max.\ cost [\%] \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")
pk = x8["4_pitch"]
assert pk["initial_block_mates"] == {"(singleton)": 12}
pm_ = [("re1_sfs-backward_keep_rate","SFS"),("re1_csfs-balanced_keep_rate","CSFS"),("re1_csfs-quality_keep_rate","CSFS (margin 0\\%)"),("re1_csfs-fast_keep_rate","CSFS (margin 5\\%)"),("re4_csfs-balanced-adaptive_keep_rate","CSFS-auto")]
w("tab_app_re_pitch.tex", HDR.format(src="report/x8/x8_results.json") + r"""\begin{table}
\caption{Share of the 12 \scen{Wind}{DT} runs (4 turbines $\times$ 3 seeds) that keep the blade pitch angle, at the fixed budget of 12 of 46 features and with adaptive stopping (CSFS-auto). In the initial clustering of \ac{CSFS}, blade pitch forms a block of its own in all 12 runs.}\label{tab:app:re_pitch}
\centering\footnotesize
\begin{tabular}{@{}""" + "r" * len(pm_) + r"""@{}}
\toprule
""" + " & ".join(l for _, l in pm_) + r""" \\
\midrule
""" + " & ".join(f"{100*pk[k]:.0f}\\%" for k, _ in pm_) + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")

# 8 RE2 model sensitivity: median [IQR] relative RMSE and runtime
r2ref = pd.read_csv(f"{R}/renewables_paper/re2_model_sensitivity.csv").set_index(["model_view","domain","method"])
parts = []
for model, frame in [("lgbm", runs[(runs.re == "re1") & (runs.fs_type == "forecast_available")]), ("mlp", runs[runs.re == "re2"])]:
    ref = frame[frame.method == "allfeat"].set_index(["domain","asset","seed"]).rmse_median
    sub = frame[frame.method.isin(["csfs-balanced","sfs-backward","f_value"])].copy()
    sub["rel"] = sub.rmse_median / sub.set_index(["domain","asset","seed"]).index.map(ref).values - 1
    sub["model_view"] = model; parts.append(sub)
both = pd.concat(parts)
mm = {"csfs-balanced":"CSFS","sfs-backward":"SFS","f_value":"Filter (F-value)"}
rows = []
for (mv, dom, meth), r_ in r2ref.iterrows():
    g_ = both[(both.model_view == mv) & (both.domain == dom) & (both.method == meth)]
    assert abs(g_.rel.median() - r_.rel_rmse_median) < 1e-4 and abs(g_.fs_runtime.median() - r_.fs_runtime_median) < 1e-2, (mv, dom, meth)
    rt = g_.fs_runtime
    rows.append(f"{'MLP' if mv=='mlp' else 'LightGBM'} & {'Wind' if dom=='wind' else 'PV'} & {mm[meth]} & {miqr(g_.rel)} & {rt.median():.0f} [{rt.quantile(.25):.0f}, {rt.quantile(.75):.0f}] \\\\")
r2a = {}
for model, frame in [("lgbm", runs[(runs.re == "re1") & (runs.fs_type == "forecast_available")]), ("mlp", runs[runs.re == "re2"])]:
    af = frame[frame.method == "allfeat"]
    for dom in ["pv", "wind"]:
        a_ = af[af.domain == dom]
        r2a[(model, dom)] = (a_.r2_median.median(), int(a_.n_selected.median()), int(frame[(frame.domain == dom) & (frame.method == "csfs-balanced")].n_selected.median()))
r2txt = "; ".join(f"{'LightGBM' if m=='lgbm' else 'MLP'} {'PV' if d=='pv' else 'wind'}: $R^2={v[0]:.3f}$, {v[2]} of {v[1]} features" for (m, d), v in r2a.items())
w("tab_re_model_sensitivity.tex", HDR.format(src="report/renewables_paper/runs.csv (checked against re2_model_sensitivity.csv)") + r"""\begin{table}
\caption{Model-family sensitivity (weather-driven scenario, fixed 25\% budget): relative test RMSE vs.\ all features in \% and selection runtime in seconds for LightGBM and MLP wrappers, each as median [interquartile range] over assets and seeds. Median test $R^2$ of the all-features model and budget (the MLP additionally receives sine/cosine encodings of the circular features): """ + r2txt + r""".}\label{tab:re_model_sensitivity}
\centering\small
\begin{tabular}{@{}lllrr@{}}
\toprule
Model & Domain & Method & $\Delta$RMSE [\%] & Runtime [s] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# 8b appendix RE3: block construction on the RE3 subset (hierarchical = RE1 csfs-balanced on the same runs)
re3 = runs[runs.re == "re3"].copy()
key3 = ["domain","asset","fs_type","seed"]
sub3 = re3[KEY].drop_duplicates()
hier = re1[re1.method == "csfs-balanced"].merge(sub3, on=KEY).assign(method="csfs-balanced-hierarchical")
both3 = pd.concat([re3, hier])
both3["rel"] = both3.rmse_median / both3.set_index(KEY).index.map(ref1).values - 1
ref3 = pd.read_csv(f"{R}/renewables_paper/re3_clustering_ablation.csv").set_index("variant")
st3 = json.load(open(f"{R}/renewables_paper/re3_cd_stats.json"))
vm = {"csfs-balanced-hierarchical":"hierarchical (default)","csfs-balanced-kmedoids":"kmedoids","csfs-balanced-feature_importance":"feature_importance","csfs-balanced-random":"random","csfs-balanced-singletons":"singletons"}
vl = {"hierarchical (default)":"Hierarchical (CSFS default)","kmedoids":"$k$-medoids","feature_importance":"Feature importance","random":"Random","singletons":"Singletons"}
rows = []
for m, v in sorted(vm.items(), key=lambda kv: st3["avg_ranks"][kv[1]]):
    g_ = both3[both3.method == m]
    assert len(g_) == ref3.loc[v, "n_runs"] and abs(g_.rel.mean() - ref3.loc[v, "rel_rmse_mean"]) < 1e-3 and abs(g_.fs_runtime.mean() - ref3.loc[v, "fs_runtime_mean"]) < 0.1, v
    rt = g_.fs_runtime
    rows.append(f"{vl[v]} & {st3['avg_ranks'][v]:.1f} & {miqr(g_.rel)} & {rt.median():.0f} [{rt.quantile(.25):.0f}, {rt.quantile(.75):.0f}] & {rt.mean():.0f} \\\\")
assets3 = sub3.groupby("domain").asset.unique()
w("tab_app_re_clustering.tex", HDR.format(src="report/renewables_paper/runs.csv (checked against re3_clustering_ablation.csv, re3_cd_stats.json)") + r"""\begin{table}
\caption{Block construction of \ac{CSFS} on a subset of the renewable assets (wind: """ + ", ".join(sorted(map(str, assets3["wind"]))) + r"""; \ac{PV}: stations """ + ", ".join(sorted(map(str, assets3["pv"]))) + r"""; both scenarios, i.e., """ + str(st3["n_blocks"]) + r""" site-tasks $\times$ 3 seeds), fixed 25\% budget, LightGBM. Average Friedman rank over the site-tasks (lower = better; Friedman $p=""" + f"{st3['friedman_p']:.3f}" + r"""$), relative test \ac{RMSE} vs.\ all features in \% and selection runtime in seconds as median [interquartile range] over runs, and mean runtime.}\label{tab:app:re_clustering}
\centering\footnotesize
\begin{tabular}{@{}lrrrr@{}}
\toprule
Blocks & Rank & $\Delta$RMSE [\%] & Runtime [s] & Mean runtime [s] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("ok")
