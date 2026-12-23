#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the records, measure, invert, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for another ground, line or noise.
# A small run: DRAWS=2 HOURS=3 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds, and
# SEIS_DISPERSION_PYTHON a Python with swprocess and NoisePy (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=8b45522c191b24295ecdd9acae21d8bec920b3eb  # the seis that is installed
export PYTHONWARNINGS=ignore  # the scripts count the warnings of seis themselves
mkdir -p data results fig

$PY scripts/01_truth.py           # data/{shots,noise}-*.npz; results/true_curves.csv, solver_check.json: by CPS
$PY scripts/02_baseline.py        # results/baseline.csv: stops if clean records do not give the truth
$PY scripts/03_measure.py         # results/{curves,measured}.csv, data/stacks.npz
$PY scripts/04_profiles.py        # results/{profiles,runs}.csv
$PY scripts/05_compare.py         # results/{curve_accuracy,profile_accuracy,vs30,searches,signs,vp_rule}.csv
$PY scripts/06_figures.py         # fig/
$PY scripts/07_stopped_search.py  # results/stopped_search.csv

# The original programs and other packages on the first draw.
$PY scripts/40_oracles.py         # results/oracle_{summary,image,pair,models}.csv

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
  --program "CPS=3.30" \
  --program "swprocess=0.3.0" --program "NoisePy=0.9.93"
