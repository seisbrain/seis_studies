#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the data, invert, locate, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for another network, other pick errors, another
# earth or other first models. A small run: DRAWS=2 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the original programs that seis's scripts/build_reference.sh builds,
# SEIS_SOURCE that seis checkout, whose Hypoinverse 39_ builds in double precision, an experiment
# (REPRODUCE.md). PROCESSES=... (default 8) is how many trace the rays.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
export OPENBLAS_NUM_THREADS=1  # the rays are traced in several processes
mkdir -p data results fig

$PY scripts/01_travel_times.py    # results/{stations,events,travel_times,given_models}.csv, solver_check.json: the truth
$PY scripts/02_picks.py           # data/picks/*.csv: the picks of each draw; results/picks.csv
$PY scripts/03_baseline.py        # results/baseline_{model,events}.csv: stops if exact picks do not give the truth
$PY scripts/04_invert.py          # results/{models,runs,delays}.csv, data/{hypocentres,fit}.parquet
$PY scripts/05_locate.py          # results/locations.parquet (not committed)
$PY scripts/06_compare.py         # results/{accuracy,coverage,delays_alone,layers,velocities,starts,told,refit,mean_model,true_delays,hypocentres,warnings}.csv
$PY scripts/07_figures.py         # fig/
$PY scripts/08_more_trials.py     # results/more_trials.csv: what 100 trial models change, and how well the true velocities fit

# The original programs.
$PY scripts/40_velest.py          # results/oracle_velest{,_summary,_sums}.csv
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-double/
$PY scripts/41_locators.py        # results/oracle_{locations,summary}.csv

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
  --program "ttcrpy=1.6.0" --program "VELEST=1995-01-03" --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07"
