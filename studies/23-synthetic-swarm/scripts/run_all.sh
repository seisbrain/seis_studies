#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the swarms and their records, make the catalogs, compare, draw, try other
# velocities and raw records, then record the environment. scripts/case.py holds all there is to change for
# another swarm, network or noise. A small run: DRAWS=1 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the original programs that seis's scripts/build_reference.sh builds:
# QSEIS makes the waves. SEIS_ETAS_PYTHON is the Python of an environment with etas 4.1.0, which makes
# the times and magnitudes. The oracles also need SEIS_SOURCE, that seis checkout, whose Hypoinverse 39_
# builds in double precision, an experiment, and SEIS_EQCORRSCAN_PYTHON, SEIS_SEISMOSTATS_PYTHON,
# SEIS_FAULT_IMAGING_PYTHON and SEIS_FAULTNVC_PYTHON (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
mkdir -p data results fig

$PY scripts/00_check_waves.py     # results/waves_check.json: stops if QSEIS as used here is wrong
$PY scripts/01_swarm.py           # results/truth.csv: the events of each draw
$PY scripts/02_records.py         # data/records/<draw>/*.mseed, data/stations.xml
$PY scripts/03_baseline.py        # results/baseline.json: stops if records without noise do not give the truth
$PY scripts/04_catalogs.py        # data/catalogs/*: the catalogs of each draw
$PY scripts/05_compare.py         # results/{found,found_by_magnitude,found_by_hour,magnitudes,places,planes,orientations,statistics,runs}.csv
$PY scripts/06_figures.py         # fig/
$PY scripts/07_dip.py             # results/dip.csv: why the main fault comes out too flat
$PY scripts/08_raw_records.py     # results/raw_records.csv: raw records for AR-AIC and for refining its picks

# The oracles: other programs on the first draw.
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-double/
$PY scripts/40_oracles.py         # results/oracle_*.json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/ (tools/check_committed.py; CONTRIBUTING.md, "Running a study").
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed runs.csv:seconds --timed "oracle_detection.json:*.seconds" --timed "oracle_relocation.json:*.seconds"
fi

ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "$SEIS_COMMIT" \
  --program "QSEIS=2006a" --program "hspec96=3.30" --program "etas=4.1.0" --program "PyOcto=0.2.2" --program "pyrocko=2026.11.20" \
  --program "FilterPicker=1.1.0" --program "Hypoinverse=1.41" --program "HypoDD=2.1b" \
  --program "EQcorrscan=0.5.2" --program "SeismoStats=1.0.1" --program "hypo_fault_imaging=0.1.1" --program "FaultNVC=0.2.0"
