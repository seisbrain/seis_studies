#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: fetch, correlate, measure, compare, draw, then record the environment.
# A small run, from the records of the first month: N_MONTHS=1 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds, and
# SEIS_DISPERSION_PYTHON a Python with SeisLib (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
mkdir -p data results fig

$PY scripts/01_fetch.py      # data/{published,records}/, data/stations.xml: skips what is there
$PY scripts/02_stacks.py     # results/windows.csv, results/stacks/ (not committed)
$PY scripts/03_measure.py    # data/measured/{velocities,shorter}.csv (not committed), results/{warnings,second_model}.csv
$PY scripts/04_compare.py    # results/{by_period,halves,by_length,cycles}.csv, {agreement,population}.json
$PY scripts/05_profile.py    # results/{mean_curves,profiles}.csv
$PY scripts/06_figures.py    # fig/

# Second opinions: SeisLib on the same stack, srfdis96 and srfdrr96 on the same profiles.
$PY scripts/40_oracles.py    # results/oracle_{seislib,srfdis96}.csv, oracle_seislib.json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/ (tools/check_committed.py; CONTRIBUTING.md, "Running a study").
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL"
fi

ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "$SEIS_COMMIT" \
  --program "SeisLib=1.2.1" --program "CPS=3.30"
