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

# The oracle: the original Hypoinverse 1.41 (hyp2000) on the same files. SEIS_BIN_DIR is the
# folder of the original programs that seis's scripts/build_reference.sh builds (REPRODUCE.md).
# It runs first, before the seis scripts rewrite results/: the oracle scripts check that the
# installed seis reproduces the committed results exactly, so a run on another seis stops here.
$PY scripts/40_oracle_hypoinverse.py    # results/oracle_*.csv|json
$PY scripts/41_oracle_figures.py        # fig/oracle_residuals.*

$PY scripts/01_datum.py
$PY scripts/02_figures.py

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "Hypoinverse=1.41"
