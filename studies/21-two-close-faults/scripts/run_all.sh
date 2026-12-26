#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the data, locate, relocate, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for other faults, another network or other errors.
# A small run: EVENTS=15 DRAWS=2 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig

# The original programs of the last steps (below), before hours of work without them.
for program in "${SEIS_BIN_DIR:-}/growclust" "${SEIS_BIN_DIR:-}/hypoDD" "${HYPODD_F64_BIN_DIR:-}/hypoDD"; do
  [ -x "$program" ] || { echo "no $program: build the original programs first (REPRODUCE.md)" >&2; exit 1; }
done
[ -d "${SEIS_SOURCE:-}/vendor/growclust" ] || { echo "set SEIS_SOURCE to a checkout of seis (REPRODUCE.md)" >&2; exit 1; }

# OpenBLAS adds long sums in another order with another number of threads, and the search for the
# least time in 01_ then ends elsewhere (by up to 0.4 ms in study 20): this is the number of the published run.
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
$PY scripts/01_travel_times.py    # results/{stations,events,travel_times}.csv, solver_check.json: the truth
$PY scripts/02_picks.py           # data/{picks,delays}-*: what the user has in each draw; results/drawn.csv
$PY scripts/03_baseline.py        # results/baseline.csv: stops if the right model does not give the faults back
$PY scripts/04_relocate.py        # results/relocations.parquet (not committed), {weight_zero,warnings}.csv
$PY scripts/05_compare.py         # results/{faults,accuracy,coverage}.csv
$PY scripts/06_figures.py         # fig/

# The oracles: the original programs on the first draw. SEIS_BIN_DIR is the folder of the programs
# that seis's scripts/build_reference.sh builds with SEIS_HYPODD=ON, and SEIS_SOURCE that seis
# checkout, from whose vendored GrowClust an experiment in double precision is built. HYPODD_F64_BIN_DIR
# is the folder of a hypoDD in double precision (REPRODUCE.md has all three).
bash scripts/39_build_growclust_f64.sh   # build/growclust_f64/
$PY scripts/40_oracles.py         # results/oracle_{events,summary,faults,stated}.csv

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
  --program "ttcrpy=1.6.0" --program "pyproj=3.8.0" --program "GrowClust=53226cf" --program "HypoDD=2.1b"
