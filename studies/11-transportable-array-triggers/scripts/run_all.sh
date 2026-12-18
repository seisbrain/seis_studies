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

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/ (staged or not).
# A rerun on the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"),
# except wall-clock times: scripts/01_monitor.py times each path, so runs.csv and timing.csv hold
# times and are compared without them (path and repeat stay), and summary.json and
# acceptance.json without the fields made from them (paired_mad, speed_ratio, and the wall-time
# criterion of acceptance.json).
TIMED="summary.json acceptance.json"
TIMED_KEYS="paired_mad speed_ratio"
TIMED_CSV="runs.csv timing.csv"
TIMED_CSV_COLUMNS="preprocess response filter detect total"
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  git rev-parse --git-dir > /dev/null 2>&1 || { echo "CHECK_COMMITTED=1 needs a git checkout" >&2; exit 1; }
  exclude=()
  for name in $TIMED $TIMED_CSV; do exclude+=(":(exclude)results/$name"); done
  git diff --exit-code --stat HEAD -- results/ ${exclude[@]+"${exclude[@]}"} \
    || { echo "results/ differs from the committed results" >&2; exit 1; }
  TIMED="$TIMED" TIMED_KEYS="$TIMED_KEYS" TIMED_CSV="$TIMED_CSV" TIMED_CSV_COLUMNS="$TIMED_CSV_COLUMNS" \
    $PY - <<'PYCHECK' || { echo "results/ differs from the committed results" >&2; exit 1; }
import csv
import io
import json
import os
import subprocess
import sys

keys = set(os.environ["TIMED_KEYS"].split())
columns = set(os.environ["TIMED_CSV_COLUMNS"].split())


def timeless(x):
    if isinstance(x, dict):
        return {k: timeless(v) for k, v in x.items() if k not in keys}
    if isinstance(x, list):
        return [timeless(v) for v in x if not (isinstance(v, dict) and str(v.get("criterion", ""))
                                              .startswith("Median seis wall time"))]
    return x


def untimed(row):
    """A CSV row without its timed columns (a name in TIMED_CSV_COLUMNS, or its name_* summaries)."""
    return {k: v for k, v in row.items() if k not in columns and k.rsplit("_", 1)[0] not in columns}


def committed(name):
    return subprocess.run(["git", "show", f"HEAD:./results/{name}"], capture_output=True, text=True, check=True).stdout


for name in os.environ["TIMED"].split():
    with open(f"results/{name}") as f:
        if timeless(json.loads(committed(name))) != timeless(json.load(f)):
            sys.exit(f"results/{name} differs from the committed file beyond its wall-clock times")
for name in os.environ["TIMED_CSV"].split():
    with open(f"results/{name}") as f:
        a, b = (list(csv.DictReader(io.StringIO(text))) for text in (committed(name), f.read()))
    if [untimed(r) for r in a] != [untimed(r) for r in b]:
        sys.exit(f"results/{name} differs from the committed file beyond its wall-clock times")
PYCHECK
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" --program "ObsPy=1.5.2"
