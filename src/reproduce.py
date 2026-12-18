#!/usr/bin/env python3
"""
Reproduce the paper from the experiment manifest (paper/experiments.yaml).

Level 1 — regenerate every table/figure/number from the archived raw results (minutes, CPU):
    uv run ./src/reproduce.py fetch --url <archive url>   # download + checksum + extract
    uv run ./src/reproduce.py verify all                  # every expected run present and complete
    uv run ./src/reproduce.py analyze all                 # -> $REPORT_DIR

Level 2 — re-run an experiment with the configs that produced the archive (hours to days):
    uv run ./src/reproduce.py run X3 --workers 56
    uv run ./src/reproduce.py run RE4 --max-cpus 128      # renewables: needs the EDP/PVOD datasets

Other:
    uv run ./src/reproduce.py list                        # manifest + results status
    uv run ./src/reproduce.py pack --out results.tar.gz   # build the Level-1 archive (+ .sha256)
    uv run ./src/reproduce.py pack --estimate 5           # quick size estimate (sampled)
    uv run ./src/reproduce.py pack --dry-run              # exact size, no archive

Expected runs are derived by expanding each experiment's grid spec / matrix with the same code
the launchers use, so the manifest cannot drift from the configs. Runs predating issue 04 carry
no code commit; newer ones record it (benchmark JSON ``git_commit``, renewables
``code_version.json``) and `verify` reports it.
"""

import argparse
import hashlib
import json
import logging
import os
import shlex
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config.constants import Paths  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "paper" / "experiments.yaml"

logging.basicConfig(level=logging.WARNING, format="%(message)s")

# What the Level-1 analyses read from a renewables / fs_grid FSLogger run dir (analyze_renewables
# collect + ledger, analyze_avail_filter, analyze_x8, analyze_fs_x2). Only these subtrees are listed:
# a run dir also holds AutoML/HPO logs, training/ and per-candidate validation and NI scores
# (~15k small files per run), which no analysis reads.
_TOP_FILES = {"status.txt", "exp_args.pkl", "feature_names_out.pkl", "code_version.json"}
_METRIC_DIRS = ["testing", "testing_available", "availability"]
_SKIP_FILES = {"predictions.npy", "test_idx.npy", "train_val_idx.npy"}


def _skip(f: Path) -> bool:
    """Per-row arrays (predictions, split and bootstrap indices): large, read by no analysis."""
    return f.name in _SKIP_FILES or "bootstrap_indices" in f.name


def _files(d: Path) -> list[Path]:
    try:
        return [Path(e.path) for e in os.scandir(d) if e.is_file()]
    except FileNotFoundError:
        return []


def run_files(run_dir: Path) -> list[Path]:
    """The files of one run dir that Level 1 needs."""
    from analyze_renewables import accepted_removals

    out = [f for f in _files(run_dir) if not _skip(f)
           and (f.name in _TOP_FILES or f.suffix == ".npy" or f.name.endswith("clusters.pkl"))]
    for sub in _METRIC_DIRS:
        out += [f for f in _files(run_dir / sub) if f.suffix == ".npy" and not _skip(f)]
    # validation/<iteration>/baseline/: neg_rmse is the ledger's baseline RMSE; duration.npy (always
    # written) keeps every validation/<iteration> dir, whose count analyze_fs_x2 uses.
    if (run_dir / "validation").is_dir():
        for it in os.scandir(run_dir / "validation"):
            kept = [f for name in ["neg_rmse.npy", "duration.npy"]
                    if (f := Path(it.path) / "baseline" / name).exists()]
            if not kept:
                # An iteration that ended without a baseline (end-of-run edge state) still counts
                # for analyze_fs_x2: keep one candidate's duration.npy so the dir survives.
                kept = sorted(Path(it.path).glob("*/duration.npy"))[:1]
            out += kept
    # non_inferiority/: only the accepted candidate per iteration (what build_ledger reads).
    for _order, _cid, _feats, cand_dir in accepted_removals(run_dir) or []:
        if cand_dir is not None:
            out += [Path(dp) / fn for dp, _, fns in os.walk(cand_dir) for fn in fns]
    return out


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    id: str
    title: str
    role: str
    pipeline: str
    configs: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    analyses: list[str] = field(default_factory=list)
    config_commit: str | None = None
    note: str | None = None


def load_manifest() -> tuple[list[Experiment], dict[str, dict]]:
    with open(MANIFEST) as f:
        m = yaml.safe_load(f)
    exps = []
    for e in m["experiments"]:
        res = e.get("results", [])
        exps.append(Experiment(**{**e, "results": [res] if isinstance(res, str) else res}))
    analyses = {a["id"]: a for a in m["analyses"]}
    return exps, analyses


def select(exps: list[Experiment], ids: list[str]) -> list[Experiment]:
    if not ids or ids == ["all"]:
        return exps
    by_id = {e.id.lower(): e for e in exps}
    missing = [i for i in ids if i.lower() not in by_id]
    if missing:
        sys.exit(f"Unknown experiment id(s): {missing}. Known: {[e.id for e in exps]}")
    return [by_id[i.lower()] for i in ids]


# ---------------------------------------------------------------------------
# Expected runs
# ---------------------------------------------------------------------------

@dataclass
class RunCheck:
    key: str
    ok: bool
    commit: str | None = None
    runtime_s: float | None = None


def benchmark_runs(exp: Experiment) -> list[RunCheck]:
    from run_fs_benchmark_grid import build_runs

    out = []
    for cfg in exp.configs:
        with open(REPO / cfg) as f:
            spec = yaml.safe_load(f)
        for run in build_runs(spec, REPO / spec["results_dir"]):
            ok, commit, rt = False, None, None
            if run.output.exists():
                try:
                    with open(run.output) as f:
                        r = json.load(f)
                    ok = bool(r.get("test_scores_selected"))
                    commit, rt = r.get("git_commit"), r.get("fs_runtime_s")
                except (json.JSONDecodeError, OSError):
                    ok = False
            out.append(RunCheck(str(run.output.relative_to(REPO)), ok, commit, rt))
    return out


def renewables_runs(exp: Experiment) -> list[RunCheck]:
    import numpy as np
    from experiments.matrix_generator import MatrixGenerator

    gen = MatrixGenerator(matrix_dir=REPO / "exp_configs" / "matrices")
    out = []
    for cfg in exp.configs:
        for params in gen.generate_experiments(gen.load_matrix(cfg)):
            d = Paths.LOGS / params["name"]
            status = (d / "status.txt").read_text().strip() if (d / "status.txt").exists() else "missing"
            ok = status == "success" and (d / "testing" / "rmse.npy").exists()
            commit = None
            if (d / "code_version.json").exists():
                commit = json.loads((d / "code_version.json").read_text()).get("git_commit")
            rt = float(np.load(d / "fs_runtime.npy").ravel()[0]) if (d / "fs_runtime.npy").exists() else None
            out.append(RunCheck(params["name"], ok, commit, rt))
    return out


def expected_runs(exp: Experiment) -> list[RunCheck]:
    if exp.pipeline == "benchmark":
        return benchmark_runs(exp)
    if exp.pipeline == "renewables":
        return renewables_runs(exp)
    return []


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_list(args) -> None:
    exps, _ = load_manifest()
    print(f"{'id':9s} {'role':11s} {'pipeline':10s} {'runs':>11s}  title")
    for e in select(exps, args.ids):
        if e.pipeline == "analysis":
            runs = "—"
        else:
            checks = expected_runs(e)
            runs = f"{sum(c.ok for c in checks)}/{len(checks)}"
        print(f"{e.id:9s} {e.role:11s} {e.pipeline:10s} {runs:>11s}  {e.title}")


def cmd_verify(args) -> None:
    exps, analyses = load_manifest()
    failed = False
    for e in select(exps, args.ids):
        if e.pipeline == "analysis":
            print(f"[{e.id}] analysis only (needs: {_needs(e, analyses) or 'nothing beyond the repo'})")
            continue
        checks = expected_runs(e)
        bad = [c for c in checks if not c.ok]
        commits = sorted({c.commit[:7] for c in checks if c.commit})
        unrecorded = sum(c.commit is None for c in checks)
        hours = sum(c.runtime_s or 0 for c in checks) / 3600
        status = "OK" if not bad else "FAIL"
        failed |= bool(bad)
        print(f"[{e.id}] {status}: {len(checks) - len(bad)}/{len(checks)} runs complete | "
              f"code commit: {', '.join(commits) or '-'}"
              f"{f' ({unrecorded} unrecorded, config {e.config_commit})' if unrecorded else ''} | "
              f"recorded FS time {hours:.1f} h")
        for c in bad[: args.show]:
            print(f"    missing/incomplete: {c.key}")
        if len(bad) > args.show:
            print(f"    ... and {len(bad) - args.show} more")
    sys.exit(1 if failed else 0)


def _needs(e: Experiment, analyses: dict) -> list[str]:
    return sorted({n for a in e.analyses for n in analyses[a].get("needs", [])})


def _fmt(cmd: str) -> str:
    return cmd.format(REPORT=Paths.REPORT, LOGS=Paths.LOGS)


def cmd_analyze(args) -> None:
    exps, analyses = load_manifest()
    wanted = {a for e in select(exps, args.ids) for a in e.analyses}
    if args.ids in ([], ["all"]) and not args.include_development:
        dev = {a for e in exps if e.role == "development" for a in e.analyses}
        paper = {a for e in exps if e.role != "development" for a in e.analyses}
        wanted -= dev - paper
    failed = []
    for aid, a in analyses.items():  # manifest order
        if aid not in wanted:
            continue
        if "datasets" in a.get("needs", []) and not args.with_datasets:
            print(f"--- {aid}: skipped (needs the raw datasets; pass --with-datasets)")
            continue
        cmds = a["cmd"] if isinstance(a["cmd"], list) else [a["cmd"]]
        print(f"--- {aid}")
        for cmd in cmds:
            cmd = _fmt(cmd)
            print(f"$ {cmd}")
            if args.dry_run:
                continue
            if subprocess.run(shlex.split(cmd), cwd=REPO).returncode != 0:
                failed.append(aid)
                break
        if not args.dry_run and aid not in failed:
            missing = [o for o in a.get("outputs", []) if not (Paths.REPORT / o).exists()]
            if missing:
                print(f"    expected outputs missing: {missing}")
                failed.append(aid)
    if failed:
        sys.exit(f"Failed analyses: {failed}")


def _launcher_running() -> bool:
    r = subprocess.run(["pgrep", "-f", "run_paper_experiments.py run"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def cmd_run(args) -> None:
    exps, _ = load_manifest()
    (e,) = select(exps, [args.id])
    if e.pipeline == "analysis":
        sys.exit(f"{e.id} has no runs of its own; use `reproduce.py analyze {e.id}`.")
    for cfg in e.configs:
        if e.pipeline == "benchmark":
            cmd = [sys.executable, "src/run_fs_benchmark_grid.py", cfg, "--workers", str(args.workers)]
            if args.dry_run:
                cmd.append("--dry-run")
        else:
            # Renewables matrices run strictly one after another: two launchers would each
            # allocate --max-cpus and oversubscribe the machine.
            if not args.dry_run and _launcher_running():
                sys.exit("Another run_paper_experiments.py launcher is running; wait for it to finish.")
            cmd = [sys.executable, "src/run_paper_experiments.py", "run", "--mode", "parallel",
                   "--max-cpus", str(args.max_cpus), cfg]
            if args.dry_run:
                cmd = [sys.executable, "src/run_paper_experiments.py", "list", cfg, "--limit", "3"]
        print("$", " ".join(cmd))
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode != 0:
            sys.exit(f"{cfg} failed (exit {r.returncode})")


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------

def archive_members(exps: list[Experiment], analyses: dict) -> list[tuple[Path, str]]:
    """(source path, archive name) for everything Level 1 reads."""
    members: dict[str, Path] = {}
    bench_dirs = {r for e in exps if e.pipeline == "benchmark" for r in e.results}
    for rd in sorted(bench_dirs):
        for p in sorted((REPO / rd).rglob("*")):
            if p.is_file() and (p.suffix == ".json" or p.name == "manifest.jsonl"):
                members[str(p.relative_to(REPO))] = p
    for base in log_roots(exps, analyses):
        for run_dir in _run_dirs(base):
            for p in run_files(run_dir):
                members["logs/" + str(p.relative_to(Paths.LOGS))] = p
    return [(p, name) for name, p in sorted(members.items())]


def log_roots(exps: list[Experiment], analyses: dict) -> list[Path]:
    roots = {n.removeprefix("logs/") for a in analyses.values() for n in a.get("needs", [])
             if n.startswith("logs/")}
    roots |= {r for e in exps if e.pipeline == "renewables" for r in e.results}
    return sorted({b for pattern in roots for b in Paths.LOGS.glob(pattern)})


def estimate(exps: list[Experiment], analyses: dict, per_root: int, seed: int = 0) -> None:
    """Size estimate from a random sample of runs per log root (exact for the benchmark JSONs)."""
    import random

    rng = random.Random(seed)
    bench = {r for e in exps if e.pipeline == "benchmark" for r in e.results}
    b_files = [p for rd in bench for p in (REPO / rd).rglob("*")
               if p.is_file() and (p.suffix == ".json" or p.name == "manifest.jsonl")]
    b_bytes = sum(p.stat().st_size for p in b_files)
    print(f"  {'fs_benchmark_results (exact)':45s} {b_bytes / 2**20:9.1f} MB {len(b_files):9d} files")
    tot_b, tot_n = b_bytes, len(b_files)
    groups: dict[str, list[Path]] = {}
    for base in log_roots(exps, analyses):
        key = "/".join(base.relative_to(Paths.LOGS).parts[:2])
        groups.setdefault(key, []).extend(_run_dirs(base))
    for key, runs in sorted(groups.items()):
        sample = rng.sample(runs, min(per_root, len(runs)))
        files = [f for r in sample for f in run_files(r)]
        scale = len(runs) / len(sample)
        nb, nf = sum(f.stat().st_size for f in files) * scale, len(files) * scale
        tot_b, tot_n = tot_b + nb, tot_n + nf
        print(f"  {'logs/' + key:45s} {nb / 2**20:9.1f} MB {nf:9.0f} files  ({len(runs)} runs, {len(sample)} sampled)")
    # tar stores a 512-byte header per file and pads each file to 512 bytes
    print(f"~{tot_n:.0f} files, ~{tot_b / 2**20:.0f} MB of data, ~{(tot_b + tot_n * 1024) / 2**20:.0f} MB as "
          f"uncompressed tar (gzip shrinks the many tiny .npy files considerably)")


def _run_dirs(base: Path):
    """FSLogger run dirs under base (dirs holding status.txt or exp_args.pkl); not descended into."""
    for dirpath, dirs, files in os.walk(base):
        if "status.txt" in files or "exp_args.pkl" in files:
            dirs.clear()
            yield Path(dirpath)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_pack(args) -> None:
    exps, analyses = load_manifest()
    if args.estimate:
        estimate(exps, analyses, args.estimate)
        return
    members = archive_members(exps, analyses)
    total = sum(p.stat().st_size for p, _ in members)
    by_top: dict[str, int] = {}
    for p, name in members:
        top = "/".join(name.split("/")[:3]) if name.startswith("logs/") else "/".join(name.split("/")[:2])
        by_top[top] = by_top.get(top, 0) + p.stat().st_size
    for k, v in sorted(by_top.items()):
        print(f"  {k:45s} {v / 2**20:9.1f} MB")
    print(f"{len(members)} files, {total / 2**20:.1f} MB uncompressed")
    if args.dry_run:
        return
    out = Path(args.out)
    with tarfile.open(out, "w:gz") as tar:
        for p, name in members:
            tar.add(p, arcname=name, recursive=False)
    digest = sha256(out)
    Path(f"{out}.sha256").write_text(f"{digest}  {out.name}\n")
    print(f"Wrote {out} ({out.stat().st_size / 2**20:.1f} MB), sha256 {digest}")


def cmd_fetch(args) -> None:
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "results.tar.gz"
    if args.url:
        print(f"Downloading {args.url} -> {archive}")
        urllib.request.urlretrieve(args.url, archive)
    elif not archive.exists():
        sys.exit("Pass --url (the Zenodo file URL), or place results.tar.gz in --dest.")
    digest = sha256(archive)
    if args.sha256 and digest != args.sha256:
        sys.exit(f"Checksum mismatch: got {digest}, expected {args.sha256}")
    print(f"sha256 {digest}{' (verified)' if args.sha256 else ' (no --sha256 given, not verified)'}")
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            if m.name.startswith("logs/"):
                target = Paths.LOGS / m.name.removeprefix("logs/")
            else:
                target = REPO / m.name
            if not m.isfile() or ".." in Path(m.name).parts:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
    print(f"Extracted fs_benchmark_results/ -> {REPO}, logs/ -> {Paths.LOGS}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="Manifest with results status")
    p.add_argument("ids", nargs="*", default=["all"])
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("verify", help="Check every expected run is present and complete")
    p.add_argument("ids", nargs="*", default=["all"])
    p.add_argument("--show", type=int, default=5, help="Missing runs to print per experiment")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("analyze", help="Run the analyses -> $REPORT_DIR")
    p.add_argument("ids", nargs="*", default=["all"])
    p.add_argument("--dry-run", action="store_true", help="Print the commands only")
    p.add_argument("--with-datasets", action="store_true", help="Also run analyses that refit on raw data")
    p.add_argument("--include-development", action="store_true", help="With 'all': also Q1")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("run", help="Re-run one experiment (Level 2)")
    p.add_argument("id")
    p.add_argument("--workers", type=int, default=8, help="Benchmark: concurrent subprocesses")
    p.add_argument("--max-cpus", type=int, default=16, help="Renewables: CPUs for the launcher")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("pack", help="Build the Level-1 results archive")
    p.add_argument("--out", default="results.tar.gz")
    p.add_argument("--dry-run", action="store_true", help="List and size every file, write nothing")
    p.add_argument("--estimate", type=int, default=0, metavar="N",
                   help="Quick size estimate from N sampled runs per log root (no archive)")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("fetch", help="Download, verify and extract the results archive")
    p.add_argument("--url", default=None)
    p.add_argument("--sha256", default=None)
    p.add_argument("--dest", default=".")
    p.set_defaults(func=cmd_fetch)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
