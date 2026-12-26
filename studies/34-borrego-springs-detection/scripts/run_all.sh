#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: fetch, filter, detect in three ways, compare, check, draw, then record the environment.
# A small run, to six hours after the mainshock: HOURS=14 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_EQCORRSCAN_PYTHON is a Python with EQcorrscan (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c  # the seis that is installed
mkdir -p data results fig

$PY scripts/01_fetch.py      # data/{published,network,records}/: skips what is there
$PY scripts/02_prepare.py    # data/filtered/, data/measured/{network.pkl,published.csv}, results/stations.csv
$PY scripts/03_detect.py     # data/measured/detections/{groups,single,single 100}.pkl, results/{detectors,warnings}.csv
$PY scripts/04_authors.py    # data/measured/detections/{authors,authors wide}.pkl, results/authors_templates.csv
$PY scripts/05_compare.py    # results/{false_events,found,matching,by_time,by_magnitude,halves,published_counts,network_picks}.csv, choice.json
$PY scripts/06_check.py      # results/check.csv
$PY scripts/07_figures.py    # fig/

# The oracle: EQcorrscan's subspace detector with the waveforms and thresholds of seis's detectors.
$PY scripts/40_oracles.py    # results/oracle_detection.json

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
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "$SEIS_COMMIT" --program "EQcorrscan=0.5.2"
