"""Class balance of the classification datasets of the development suite -> paper/benchmark_class_balance.csv.

Usage: uv run python scripts/paper_tables/make_class_balance.py [REPO_DIR] [SEED]
Same data path as run_fs_benchmark.py: get_benchmark(name, random_seed) (seeded shuffle), then the first
`max_rows` rows of the dev grid (exp_configs/fs_grid_q2.yaml), so covertype is its 100k-row subsample.
Read by make_tables.py (the "Classes" column of tab_benchmark_datasets.tex).
"""
import sys
from pathlib import Path
import pandas as pd
import yaml

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
sys.path.insert(0, str(REPO / "src"))
from data.benchmarks import get_benchmark  # noqa: E402

grid = yaml.safe_load((REPO / "exp_configs" / "fs_grid_q2.yaml").read_text())
rows = []
for d in grid["datasets"]:
    if d["task"] != "classification":
        continue
    b = get_benchmark(d["name"], random_seed=SEED)
    y = b.y.iloc[: d["max_rows"]] if d.get("max_rows") else b.y
    share = y.value_counts(normalize=True)
    rows.append(dict(dataset=d["name"], n_classes=y.nunique(), minority_share=share.min(), majority_share=share.max()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(REPO / "paper" / "benchmark_class_balance.csv", index=False)
