#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the data, locate, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for another network, other pick errors or another
# model. A small run: EVENTS=3 DRAWS=3 MODELS="true3d mean" bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig

# OpenBLAS adds long sums in another order with another number of threads, and the search for the
# least time in 01_ then ends up to 0.3 ms elsewhere: this is the number of the published run.
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
$PY scripts/01_travel_times.py    # results/{stations,events,travel_times}.csv, solver_check.json: the truth
$PY scripts/02_picks.py           # data/picks/*.xml: the picks of each draw; results/picks.csv
$PY scripts/03_baseline.py        # results/baseline.csv: stops if the right model does not give the truth
$PY scripts/04_locate.py          # results/locations.parquet (not committed), delays.csv
$PY scripts/05_compare.py         # results/{accuracy,coverage,warnings,above_ground,shifts}.csv
$PY scripts/06_figures.py         # fig/

# The oracles: the original programs on the first draw. SEIS_BIN_DIR is the folder of the programs
# that seis's scripts/build_reference.sh builds; SEIS_SOURCE is that seis checkout, whose
# Hypoinverse 39_ builds in double precision, two experiments (REPRODUCE.md).
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-{double,exact}/
$PY scripts/40_oracles.py         # results/oracle_{events,summary,shares}.csv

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
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" \
  --program "ttcrpy=1.6.0" --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07"
