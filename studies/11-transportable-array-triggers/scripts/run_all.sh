#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study from data to figures, then record the environment.
# Python runs isolated (-I) because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig
# Only for stories that use them:
export OPSDATA_PATH="${OPSDATA_PATH:-$PWD/data/obsplus}"
# export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)

$PY scripts/01_monitor.py
$PY scripts/02_figures.py

# The oracle: ObsPy, each stage on seis's own output from the stage before (seis's tests compare
# these ports with ObsPy). After the seis scripts: it first checks that its copy of the seis steps
# reproduces the triggers this run wrote.
$PY scripts/40_oracle_obspy.py          # results/oracle_*.csv|json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/. A rerun on
# the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"), except
# the wall-clock timings, which change on every run: runs.csv and timing.csv, and in summary.json
# and acceptance.json the fields made from them (paired_mad, speed_ratio, the wall-time criterion).
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  git rev-parse --git-dir > /dev/null 2>&1 || { echo "CHECK_COMMITTED=1 needs a git checkout" >&2; exit 1; }
  git diff --exit-code --stat -- results/ ':(exclude)results/runs.csv' ':(exclude)results/timing.csv' \
    ':(exclude)results/summary.json' ':(exclude)results/acceptance.json' \
    || { echo "results/ differs from the committed results" >&2; exit 1; }
  for f in summary.json acceptance.json; do
    git show "HEAD:./results/$f" | $PY -c '
import json, sys
def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("paired_mad", "speed_ratio")}
    if isinstance(x, list):
        return [strip(v) for v in x
                if not (isinstance(v, dict) and str(v.get("criterion", "")).startswith("Median seis wall time"))]
    return x
sys.exit(strip(json.load(sys.stdin)) != strip(json.load(open(sys.argv[1]))))
' "results/$f" || { echo "results/$f differs from the committed results" >&2; exit 1; }
  done
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" --program "ObsPy=1.5.2"
