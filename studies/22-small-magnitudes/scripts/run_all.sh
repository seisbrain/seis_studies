#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the seismograms, measure, compare, draw, then record the environment.
# scripts/case.py holds all there is to change for other sources, sites, noise or stations.
# A small run: DRAWS=1 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig

# The seismograms are the original hspec96's: SEIS_BIN_DIR is the folder of the programs that seis's
# scripts/build_reference.sh builds (REPRODUCE.md).
$PY scripts/01_greens.py          # data/basis.npz, results/check.json: stops if a check fails
$PY scripts/02_measure.py         # results/{sources,sites}.csv, and the measurements (not committed)
$PY scripts/03_compare.py         # results/{accuracy,within_two,few_stations,usable_fits,coverage,order,rules}.csv: stops if clean records fail
$PY scripts/04_figures.py         # fig/

# The oracles, on the first draw: ObsPy for ML, SourceSpec 1.8 for the spectra and fits.
$PY scripts/40_oracles.py         # results/oracle_{ml,spectra,fits,averages,accuracy,summary,rounding}.csv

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
  --program "hspec96=3.30" --program "ObsPy=1.5.2" --program "SourceSpec=1.8"
