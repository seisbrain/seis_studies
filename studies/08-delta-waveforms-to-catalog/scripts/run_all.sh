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
$PY scripts/01_delta.py
$PY scripts/02_figures.py

# The oracles, stage by stage on seis's output and then chained: ObsPy, filterpicker 1.1.0,
# PyOcto 0.2.2 and Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR: REPRODUCE.md). After the seis
# scripts: it first checks that its copy of the seis steps reproduces the results this run wrote.
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-double/, an experiment: hyp2000 in double precision with more precise angle constants, from SEIS_SOURCE
$PY scripts/40_oracle_chain.py         # results/oracle_*.csv|json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). If a seis step records
# wall-clock times, add --timed FILE:PATH for each (for example --timed summary.json:*.seconds).
# No step of this study records wall-clock times.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL"
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" --program "ObsPy=1.5.2" --program "filterpicker=1.1.0" --program "PyOcto=0.2.2" --program "pyproj=$($PY -c 'from importlib.metadata import version; print(version("pyproj"))')" --program "Hypoinverse=1.41" \
  --note "Experiment, not oracle: hyp2000 with -freal-4-real-8 and more precise angle constants (scripts/39_build_hyp2000_double.sh)."
