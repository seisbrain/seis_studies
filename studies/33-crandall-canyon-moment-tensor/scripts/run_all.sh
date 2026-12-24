#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: fetch the records, invert the real and the made-up events, check, draw, compare with the
# original, then record the environment. scripts/case.py holds what the study chose. A small run, with 6 made-up
# events of each kind:
#   N_EVENTS=6 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds (REPRODUCE.md).
# Python runs isolated (-I) because data/ is untrusted.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=8f97913d2a3354ae4fa711aa2bead679abee156a  # the seis that is installed
mkdir -p data results fig
rm -rf data/derived  # the Green's functions of an earlier run

$PY scripts/01_fetch.py         # data/records/<event>/ (36 MB; files that are there stay)
$PY scripts/02_events.py        # results/{by_depth,solutions,halves,defaults}.csv, warnings.json
$PY scripts/03_made_up.py       # results/{made_up,made_up_truth}.csv
$PY scripts/04_checks.py        # results/{least_squares,peaks,held,first_values,double_couple_mode}.csv
$PY scripts/05_first_motions.py # results/{first_motions,all_down}.csv
$PY scripts/06_cases.py         # results/{cases,in_wrong_models,signs,cutoffs,real_events,halves_spread}.csv
$PY scripts/07_figures.py       # fig/

# The original ISOLA on the same records.
$PY scripts/40_oracle_isola.py  # results/oracle_isola.csv, oracle_tolerances.json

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
  --program "ISOLA-BaBoo=2024"
