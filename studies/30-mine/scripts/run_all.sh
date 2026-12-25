#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the data, simulate, locate, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for another mine, network or pick error.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the original programs that seis's scripts/build_reference.sh builds
# (REPRODUCE.md): SPECFEM2D makes the waves, Hypoinverse and NonLinLoc are the oracles. The
# simulations took 11 to 19 hours of one core in all; data/waves/ keeps those that are done: empty it
# after a change of scripts/case.py.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # one core for each of WORKERS
mkdir -p data results fig

$PY scripts/01_events.py       # results/{events,travel_times}.csv: the truth
$PY scripts/02_simulate.py     # data/waves/, results/simulations.csv
$PY scripts/03_check_times.py  # results/{ray_check,ray_check_summary,ray_check_pulse,wave_check}.csv: stops if rays and waves differ
$PY scripts/04_picks.py        # data/picks.parquet, results/picks.csv
$PY scripts/05_baseline.py     # results/{baseline,baseline_summary}.csv: stops if the right model does not give the truth
$PY scripts/06_locate.py       # data/locations.parquet
$PY scripts/07_compare.py      # results/{accuracy,coverage,side,panel_alone,layers_alone,warnings,shifts}.csv
$PY scripts/08_picker.py       # results/{picker,picker_receivers}.csv
$PY scripts/09_kinds.py        # results/{kinds,kinds_named,kinds_events,kinds_baseline}.csv
$PY scripts/10_figures.py      # fig/

# The oracles: the original programs on the first draw, and SPECFEM2D beside seis's version of it.
$PY scripts/40_oracles.py      # results/oracle_{events,summary,shares,waves}.csv, results/oracle_tolerances.json
# Three simulations again, against those kept. WAVES_COMMIT is the seis that made data/waves/, if not this one.
$PY scripts/41_repeat.py "$SEIS_COMMIT" "${WAVES_COMMIT:-$SEIS_COMMIT}"  # results/repeated_simulations.csv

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
  --program "SPECFEM2D=8.1.0" --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07" \
  --note "Simulations that are done are kept; making them all took 11 to 19 hours of one core."
