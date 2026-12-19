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

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). If a seis step records
# wall-clock times, add --timed FILE:PATH for each (for example --timed summary.json:*.seconds).
# scripts/01_correlations.py and 02_measure.py record their run times.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed measurement.json:seconds --timed processing.csv:seconds
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" --program "ObsPy=1.5.2" --program "Julia=1.10.10" --program "SeisDvv.jl=0f8fa8fb79e4c82f81de94305fa327bc79470a97" --program "SeisNoise.jl=a8c5aa1b8d86f738fd13c0591ef15e660e23bdb0" \
  --note "The study itself ran on 2026-12-17 (the page's date); this record is of its end-to-end rerun with the oracle comparisons."
