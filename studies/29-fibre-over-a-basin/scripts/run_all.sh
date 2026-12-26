#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: simulate, make the records, measure, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for another ground, cable or noise.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds
# (REPRODUCE.md). The simulations take 54 hours of one core in all;
# data/motion/ keeps those that are done.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
export PYTHONWARNINGS=ignore  # the scripts count the warnings of seis themselves
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # one core for each of WORKERS
mkdir -p data results fig

$PY scripts/01_simulate.py   # data/motion/, results/simulations.csv
$PY scripts/02_observe.py    # data/observed/: what the user has
$PY scripts/03_truth.py      # results/true_curves.csv: by srfdis96
$PY scripts/04_baseline.py   # results/{data_check,baseline}.csv: stops if flat layers do not give the truth
$PY scripts/05_measure.py    # data/{curves,profiles}.csv, results/stretches.csv
$PY scripts/06_stations.py   # results/station_{depths,ratios,signal}.csv
$PY scripts/07_edges.py      # results/edges.csv
$PY scripts/08_compare.py    # results/{curve_errors,profile_errors,by_distance,first_table,modes,same_stretch,profile_ends,station_misses}.csv
$PY scripts/09_strain.py     # results/strain_motion.csv
$PY scripts/10_signs.py      # results/{signs,sign_counts,sign_ends}.csv
$PY scripts/11_figures.py    # fig/

# The records and curves of seis against those of the original programs.
$PY scripts/40_oracles.py    # results/{element_sides,oracle_missing,oracle_summary}.csv, results/oracle_tolerances.json
# Two simulations again, against those kept.
$PY scripts/41_repeat.py     # results/repeated_simulations.csv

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
  --program "SPECFEM2D=8.1.0" --program "CPS=3.30" \
  --note "Simulations that are done are kept; making them all took 54 hours of one core."
