#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the waves and the records, correlate, measure, compare, draw, then record the
# environment. scripts/case.py holds all there is to change for another ground, network, change or noise.
# A small run: DRAWS=4 DAYS=200 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds, SEIS_JULIA and
# SEIS_SEISDVV_PROJECT name Julia and its project with SeisDvv.jl (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e967691adfdfa0b2a1fd3933362f2f9a3315e2f8  # the seis that is installed
mkdir -p data results fig

$PY scripts/01_waves.py           # data/waves/*.npy: SPECFEM2D, 13 runs; those that are there are kept
$PY scripts/02_truth.py           # results/{stretched_axis,layer_truth}.csv: stops if the axis is not stretched
$PY scripts/03_baseline.py        # results/baseline.csv: stops if clean correlations do not give the truth
$PY scripts/04_correlations.py    # data/stacks/*.pkl; results/days.csv
$PY scripts/05_measure.py         # data/measured.parquet; results/{layer_clean,example,example_wcc}.csv
$PY scripts/06_compare.py         # results/{sizes,smallest,direct_wave,shapes,year,stretching_error,layer}.csv
$PY scripts/07_figures.py         # fig/

# The oracle: SeisDvv.jl on the same correlations.
$PY scripts/40_oracle.py          # results/{oracle,oracle_accuracy,oracle_trap,windows}.csv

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
  --program "SeisDvv.jl=0f8fa8fb79e4c82f81de94305fa327bc79470a97" --program "SeisNoise.jl=a8c5aa1b8d86f738fd13c0591ef15e660e23bdb0"
