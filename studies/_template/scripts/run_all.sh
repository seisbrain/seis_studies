#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study from data to figures, then record the environment.
# Fetch steps skip files they already have. Python runs isolated (-I)
# because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p data results fig

bash scripts/01_fetch_catalog.sh        # data/catalog.csv

# The oracles: the original programs on the same inputs (CONTRIBUTING.md, "Oracles"), from 40_.
# SEIS_BIN_DIR is the folder of the programs seis's scripts/build_reference.sh builds. They run
# before the seis scripts rewrite results/: each first checks that the installed seis reproduces
# the committed results exactly, so a run on another seis stops here.
# $PY scripts/40_oracle_hypoinverse.py  # results/oracle_*.csv|json, fig/oracle_*

$PY scripts/02_catalog_summary.py       # results/catalog_summary.json, fig/catalog_summary.{png,dark.png,csv}

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program (an original binary) the study ran.
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START"
