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
# SEIS_HYPODD=ON; HYPODD_O0_BIN_DIR, if set, that of an unoptimised build, and HYPODD_F64_BIN_DIR
# that of a build with -fdefault-real-8 -fdefault-double-8, an experiment for study 12 (REPRODUCE.md).
$PY scripts/40_oracle_ph2dt.py         # results/oracle_ph2dt.json
$PY scripts/41_oracle_hypodd.py        # results/oracle_*.csv|json
$PY scripts/42_oracle_figures.py       # fig/oracle_residuals.*, fig/oracle_iterations.*

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). If a seis step records
# wall-clock times, add --timed FILE:PATH for each (for example --timed summary.json:*.seconds).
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
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "HypoDD=2.1b" \
  --note "Oracle builds, conda-forge gfortran 15.3: ph2dt and hypoDD of HypoDD 2.1b (upstream commit fb40407; the build changes nothing in the source but its array dimensions) by seis's build_reference.sh with SEIS_HYPODD=ON (CMake Release: -O3 -std=legacy -fallow-argument-mismatch -mcmodel=medium), and hypoDD and ph2dt at -O0 (CMake Debug, HYPODD_O0_BIN_DIR), and, as an experiment, hypoDD with -fdefault-real-8 -fdefault-double-8 added (HYPODD_F64_BIN_DIR), which the committed results include. The study itself ran on 2026-12-17 (the page's date); this record is of its end-to-end rerun with the oracle comparisons."
