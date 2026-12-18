#!/usr/bin/env bash
# Renewables campaign driver: runs the RE matrices sequentially, each with the
# resource-aware parallel launcher capped at half the box (128 of 256 CPUs).
# Usage: scripts/run_renewables_campaign.sh <matrix1.yaml> [matrix2.yaml ...]
set -uo pipefail
cd "$(dirname "$0")/.."

MAX_CPUS=${MAX_CPUS:-128}

for m in "$@"; do
    echo "=============================================================="
    echo "$(date '+%F %T') launching matrix: $m (max_cpus=$MAX_CPUS)"
    echo "=============================================================="
    uv run ./src/run_paper_experiments.py run "$m" --mode parallel --max-cpus "$MAX_CPUS"
    echo "$(date '+%F %T') finished matrix: $m (exit=$?)"
done
