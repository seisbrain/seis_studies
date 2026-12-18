#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study from data to figures, then record the environment.
# Python runs isolated (-I) because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig
# Only for stories that use them:
export OPSDATA_PATH="${OPSDATA_PATH:-$PWD/data/obsplus}"
# export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)
$PY scripts/01_locations.py
$PY scripts/02_figures.py

# The oracles: the original Hypoinverse 1.41 (hyp2000) and NonLinLoc (Vel2Grid, Grid2Time, NLLoc)
# on the same picks, stations and model, against the results above (they first check that the
# installed seis reproduces them). SEIS_BIN_DIR is the folder of the programs seis's
# scripts/build_reference.sh builds (REPRODUCE.md).
$PY scripts/40_oracle_locations.py     # results/oracle_*.csv, oracle_locations.json
$PY scripts/41_oracle_figures.py       # fig/oracle_depths.*

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/. A rerun on
# the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study").
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  git rev-parse --git-dir > /dev/null 2>&1 || { echo "CHECK_COMMITTED=1 needs a git checkout" >&2; exit 1; }
  git diff --exit-code --stat HEAD -- results/ || { echo "results/ differs from the committed results" >&2; exit 1; }
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07"
