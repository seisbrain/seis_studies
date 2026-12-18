#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study from data to figures, then record the environment.
# Python runs isolated (-I) because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig
# Only for stories that use them:
# export OPSDATA_PATH="${OPSDATA_PATH:-$PWD/data/obsplus}"
# export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)
$PY scripts/01_correlations.py
$PY scripts/02_measure.py
$PY scripts/03_figures.py

# The oracles: ObsPy's response removal on the same day files, and SeisDvv.jl, the original of the
# dv/v methods, through Julia (SEIS_JULIA, SEIS_SEISDVV_PROJECT: REPRODUCE.md). After the seis
# scripts: it first checks that its copy of the seis steps reproduces the results this run wrote.
$PY scripts/40_oracle_dvv.py            # results/oracle_*.csv|json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/ (staged or not).
# A rerun on the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"),
# except wall-clock times: scripts/01_correlations.py and 02_measure.py record their run times, so
# processing.csv is compared without its seconds column and measurement.json without its
# seconds.
TIMED="measurement.json"
TIMED_KEYS="seconds"
TIMED_CSV="processing.csv"
TIMED_CSV_COLUMNS="seconds"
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
        return [timeless(v) for v in x]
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
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" --program "ObsPy=1.5.2" --program "Julia=1.10.10" --program "SeisDvv.jl=0f8fa8fb79e4c82f81de94305fa327bc79470a97" --program "SeisNoise.jl=a8c5aa1b8d86f738fd13c0591ef15e660e23bdb0"
