# Paper tables (MLWA manuscript)

Generate every `tables/tab_*.tex` of the LaTeX project from the saved report artifacts.
Each script checks its central values against the stored summaries and aborts on a mismatch.

```bash
uv run python scripts/paper_tables/make_class_balance.py .
uv run python -I scripts/paper_tables/make_tables.py $PWD/report $PWD/paper ../overleaf-mlwa2026
uv run python scripts/paper_tables/make_tables_claims.py report . ../overleaf-mlwa2026
```

`make_class_balance.py`: regenerates `paper/benchmark_class_balance.csv` (number of classes, minority/majority share of the
7 classification datasets of the development suite; seed 42, row cap from `exp_configs/fs_grid_q2.yaml`, so covertype is its
100k-row subsample). Input of `make_tables.py` (the "Classes" column of `tab_benchmark_datasets.tex`); run it first.
`make_tables.py`: datasets (development + confirmatory), selection quality, non-inferiority vs. SFS on the
development suite (needs `report/fs_q2/q2_ni_vs_sfs.csv` from `analyze_fs_benchmark.py --phase q2`), speedup decomposition, confirmatory hypotheses,
renewables fixed budget, CSFS-auto, literature sets, model sensitivity, and the renewables appendix tables
(fixed-budget fallback removals vs. gap to SFS, wind wd selection frequencies, CSFS-auto validation vs. test).
`make_tables_claims.py`: tight margin (needs `report/fs_q4_tight_margin/`), removal ledger,
method configurations.
