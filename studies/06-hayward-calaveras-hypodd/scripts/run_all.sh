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
# export OPSDATA_PATH="${OPSDATA_PATH:-$PWD/data/obsplus}"
# export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)

$PY scripts/01_compare.py
$PY scripts/02_figures.py
$PY scripts/03_depth_scale.py

# The oracles: the original ph2dt and hypoDD (HypoDD 2.1b) on the same inputs, run as black boxes,
# against the results above (each first checks that the installed seis reproduces them).
# SEIS_BIN_DIR is the folder of the programs seis's scripts/build_reference.sh builds with
# SEIS_HYPODD=ON; HYPODD_O0_BIN_DIR, if set, that of an unoptimised build (REPRODUCE.md).
$PY scripts/40_oracle_ph2dt.py         # results/oracle_ph2dt.json
$PY scripts/41_oracle_hypodd.py        # results/oracle_*.csv|json
$PY scripts/42_oracle_figures.py       # fig/oracle_residuals.*, fig/oracle_iterations.*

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
  --program "HypoDD=2.1b"
