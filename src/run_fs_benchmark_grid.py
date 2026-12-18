"""
Parallel sweep driver for the feature-selection benchmark study.

Expands a YAML grid spec into the Cartesian product of (dataset x FS config x seed),
runs each as an isolated ``run_fs_benchmark.py`` subprocess (one JSON per run), and
parallelises across worker slots. Designed for an unattended multi-day sweep:

- **Idempotent / resumable**: a run whose output JSON already exists is skipped, so the
  sweep can be killed and restarted without repeating work.
- **Fault tolerant**: a failing run is recorded in ``manifest.jsonl`` and does not abort
  the sweep.
- **Thread-pinned**: each subprocess is limited to a single BLAS/OpenMP thread so that
  ``--workers`` controls the true parallelism without oversubscription.

The grid spec separates *datasets* (with their per-dataset budget/seeds/caps) from *FS
configs* (a named set of CLI flags), and crosses them; a config may restrict itself to
certain tasks (e.g. the regression-only baselines), and may set its own ``n_features`` to
override the dataset's (e.g. an early-stopping arm whose ``n_features`` is only a floor,
run next to fixed-budget arms).

Usage
-----
    # Preview the run list and count (no execution):
    python src/run_fs_benchmark_grid.py exp_configs/fs_grid_q1.yaml --dry-run

    # Launch the sweep on 16 workers:
    python src/run_fs_benchmark_grid.py exp_configs/fs_grid_q1.yaml --workers 16

See ``exp_configs/fs_grid_q1.yaml`` / ``fs_grid_q2.yaml`` for the spec format.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_selection.spec import FeatureSelectionSpec  # noqa: E402

RUNNER = Path(__file__).resolve().parent / "run_fs_benchmark.py"


@dataclass
class Run:
    """One fully resolved benchmark run."""

    dataset: str
    config_name: str
    seed: int
    spec: FeatureSelectionSpec
    runner_args: list[str]  # benchmark/orchestration flags, not part of the spec
    output: Path
    budget: Any = None  # feature-budget label for sweep runs (None outside a sweep)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        budget = "" if self.budget is None else f"/nf{self.budget}"
        return f"{self.dataset}/{self.config_name}{budget}/seed{self.seed}"

    @property
    def cmd(self) -> list[str]:
        """Full argv. The feature-selection half is the spec's own serialisation."""
        return [
            sys.executable,
            str(RUNNER),
            *self.runner_args,
            *self.spec.to_cli_flags(),
        ]


def build_runs(spec: dict[str, Any], results_dir: Path) -> list[Run]:
    """Expand the grid spec into the deduplicated list of runs."""
    global_seeds = spec.get("seeds", [42])
    eval_models = spec.get("eval_models", "lgbm")
    if isinstance(eval_models, list):
        eval_models = ",".join(eval_models)
    wrapper_model = spec.get("model", "lgbm")
    n_bootstrap = spec.get("n_bootstrap", 100)

    # Optional feature-budget sweep: a top-level (or per-dataset) `budgets` list expands
    # each run over several n_features values, with the budget in the run identity/path.
    # Absent -> single run per dataset at its own `n_features` (original behaviour).
    global_budgets = spec.get("budgets")

    runs: list[Run] = []
    seen: set[str] = set()
    for ds in spec["datasets"]:
        ds_task = ds["task"]
        ds_seeds = ds.get("seeds", global_seeds)
        ds_budgets = ds.get("budgets", global_budgets)
        budget_list = ds_budgets if ds_budgets is not None else [None]
        for cfg in spec["configs"]:
            allowed_tasks = cfg.get("tasks")
            if allowed_tasks is not None and ds_task not in allowed_tasks:
                continue
            if "n_features" in cfg and ds_budgets is not None:
                raise ValueError(
                    f"Config {cfg['name']!r} sets n_features, which conflicts with the "
                    f"budget sweep on dataset {ds['name']!r}."
                )
            for budget in budget_list:
                if budget is not None:
                    n_features = budget
                else:
                    n_features = cfg.get("n_features", ds["n_features"])
                if budget is None:
                    out_dir = results_dir / ds["name"] / cfg["name"]
                    name = f"fs_grid/{results_dir.name}/{ds['name']}/{cfg['name']}"
                else:
                    out_dir = results_dir / ds["name"] / cfg["name"] / f"nf{budget}"
                    name = f"fs_grid/{results_dir.name}/{ds['name']}/{cfg['name']}/nf{budget}"
                for seed in ds_seeds:
                    output = out_dir / f"seed{seed}.json"
                    fs_spec = FeatureSelectionSpec.from_flag_dict(
                        cfg.get("args", {}),
                        fs_method=cfg["fs_method"],
                        estimator_name=wrapper_model,
                        n_features_to_select=n_features,
                        scoring=ds.get("scoring"),
                    ).model_copy(
                        update={
                            "random_seed": seed,
                            "bootstrap_sample_size": n_bootstrap,
                        }
                    )
                    runner_args = [
                        "--benchmark", ds["name"],
                        "--eval-models", eval_models,
                        "--output", str(output),
                        "--name", f"{name}/seed{seed}",
                    ]
                    if ds.get("max_rows") is not None:
                        runner_args += ["--max-rows", str(ds["max_rows"])]

                    run = Run(
                        ds["name"],
                        cfg["name"],
                        seed,
                        fs_spec,
                        runner_args,
                        output,
                        budget=budget,
                    )
                    if run.key in seen:
                        raise ValueError(f"Duplicate run key {run.key} - check the spec.")
                    seen.add(run.key)
                    runs.append(run)
    return runs


def _worker_env() -> dict[str, str]:
    """Single-thread the numeric libraries so --workers controls true parallelism."""
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        # BLAS/OpenMP caps above do not bind LightGBM/XGBoost, which set the booster's
        # num_threads from n_jobs (default -1 = all cores). This caps the tree
        # estimators built in get_sklearn_estim to one thread per worker too.
        FS_ESTIMATOR_N_JOBS="1",
    )
    return env


def execute(run: Run, timeout: Optional[float]) -> dict[str, Any]:
    """Run a single benchmark subprocess and return a manifest record."""
    run.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            run.cmd,
            env=_worker_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        ok = proc.returncode == 0 and run.output.exists()
        return {
            "key": run.key,
            "status": "ok" if ok else "failed",
            "returncode": proc.returncode,
            "runtime_s": time.perf_counter() - t0,
            "output": str(run.output),
            "stderr_tail": proc.stderr.decode(errors="replace")[-2000:] if not ok else "",
        }
    except subprocess.TimeoutExpired:
        return {
            "key": run.key,
            "status": "timeout",
            "runtime_s": time.perf_counter() - t0,
            "output": str(run.output),
            "stderr_tail": f"timeout after {timeout}s",
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "key": run.key,
            "status": "error",
            "runtime_s": time.perf_counter() - t0,
            "output": str(run.output),
            "stderr_tail": repr(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", help="YAML grid spec file.")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent subprocesses.")
    parser.add_argument("--dry-run", action="store_true", help="Print the run list and counts; do not execute.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N (pending) runs.")
    parser.add_argument("--timeout", type=float, default=None, help="Per-run timeout in seconds (None = no limit).")
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Override the spec's results_dir (default: spec value, relative to CWD).",
    )
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = yaml.safe_load(f)

    results_dir = Path(args.results_dir or spec["results_dir"]).resolve()
    runs = build_runs(spec, results_dir)
    pending = [r for r in runs if not r.output.exists()]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Spec: {args.spec}")
    print(f"Results dir: {results_dir}")
    print(f"Total runs: {len(runs)} | already done: {len(runs) - len([r for r in runs if not r.output.exists()])} "
          f"| pending: {len(pending)}")

    if args.dry_run:
        for r in pending[:50]:
            print(f"  {r.key}\n    {' '.join(r.cmd)}")
        if len(pending) > 50:
            print(f"  ... (+{len(pending) - 50} more)")
        return

    if not pending:
        print("Nothing to do - all runs already have output JSONs.")
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "manifest.jsonl"
    t_start = time.perf_counter()
    done = 0
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(manifest_path, "a") as manifest:
        futures = {pool.submit(execute, r, args.timeout): r for r in pending}
        for fut in as_completed(futures):
            record = fut.result()
            done += 1
            counts[record["status"]] = counts.get(record["status"], 0) + 1
            manifest.write(json.dumps(record) + "\n")
            manifest.flush()
            elapsed = time.perf_counter() - t_start
            rate = done / elapsed if elapsed else 0.0
            eta = (len(pending) - done) / rate if rate else float("inf")
            flag = "" if record["status"] == "ok" else f"  <-- {record['status'].upper()}"
            print(
                f"[{done}/{len(pending)}] {record['key']} {record['status']} "
                f"({record['runtime_s']:.1f}s) | ETA {eta / 60:.1f} min{flag}"
            )

    print(f"\nDone in {(time.perf_counter() - t_start) / 60:.1f} min. Status counts: {counts}")
    print(f"Manifest: {manifest_path}")
    failed = [s for s in counts if s != "ok"]
    if failed:
        print(f"WARNING: {sum(counts[s] for s in failed)} runs did not succeed; inspect the manifest stderr_tail.")


if __name__ == "__main__":
    main()
