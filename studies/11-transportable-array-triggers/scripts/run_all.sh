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

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). If a seis step records
# wall-clock times, add --timed FILE:PATH for each (for example --timed summary.json:*.seconds).
# scripts/01_monitor.py times each path: runs.csv and timing.csv hold the times, summary.json the
# statistics made from them, and acceptance.json the wall-time criterion's limit (computed from the
# times), value and verdict (item 7).
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed summary.json:paired_mad --timed summary.json:speed_ratio \
    --timed acceptance.json:7.limit --timed acceptance.json:7.observed --timed acceptance.json:7.verdict \
    --timed runs.csv:preprocess --timed runs.csv:response --timed runs.csv:filter \
    --timed runs.csv:detect --timed runs.csv:total \
    --timed "timing.csv:preprocess_*" --timed "timing.csv:response_*" --timed "timing.csv:filter_*" \
    --timed "timing.csv:detect_*" --timed "timing.csv:total_*"
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "a7a89439b874649913c50de03e79bcd06cae4691" --program "ObsPy=1.5.2"
