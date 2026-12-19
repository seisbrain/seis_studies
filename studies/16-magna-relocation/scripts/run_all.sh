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
$PY scripts/01_relocate.py
$PY scripts/02_figures.py
$PY scripts/03_outliers.py

# The oracles: the original GrowClust, ph2dt and hypoDD on the same inputs, against the results
# above (it first checks that the installed seis reproduces them). SEIS_BIN_DIR is the folder of
# the programs seis's scripts/build_reference.sh builds with SEIS_HYPODD=ON (REPRODUCE.md).
# scripts/40_build_growclust_f64.sh builds an experiment, GrowClust in double precision, from a
# seis checkout (SEIS_SOURCE=...); the oracle script runs it when it is there.
if [ -n "${SEIS_SOURCE:-}" ]; then bash scripts/40_build_growclust_f64.sh; fi
$PY scripts/41_oracle_relocation.py    # results/oracle_*.csv, oracle_relocation.json
$PY scripts/42_oracle_delays.py        # results/oracle_delays.csv, oracle_delays.json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). If a seis step records
# wall-clock times, add --timed FILE:PATH for each: here scripts/01_relocate.py's correlation_s in
# waveforms.json and seconds in summary.json.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed waveforms.json:correlation_s --timed 'summary.json:*.seconds'
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "GrowClust=53226cf" --program "HypoDD=2.1b" --program "ObsPy=1.5.2" \
  --note "Oracle builds, conda-forge gfortran 15.3: GrowClust as seis vendors it (upstream commit 53226cf) and ph2dt and hypoDD of HypoDD 2.1b (upstream commit fb40407; the build changes nothing in the source but its array dimensions) by seis's build_reference.sh with SEIS_HYPODD=ON (CMake Release: -O3 -std=legacy -fallow-argument-mismatch -mcmodel=medium). The committed results also include the upstream GrowClust source at that commit (-O3 -mcmodel=medium, and -O0; GROWCLUST_UPSTREAM_SRC), GrowClust with every real in double precision (scripts/40_build_growclust_f64.sh, -O3 -fdefault-real-8 -fdefault-double-8 -mcmodel=medium; SEIS_SOURCE) and hypoDD and ph2dt at -O0 (CMake Debug, HYPODD_O0_BIN_DIR). The oracle script writes the GrowClust differential times and coefficients of xcordata.txt with %.17g through an in-memory copy of seis.test.reference.growclust.core.write_inputs (bbe14a0's prints %.5f and %.4f; asserted); the printed input is a separate experiment. seis PR #55 makes this unnecessary for later seis versions. The study itself ran on 2026-12-17 (the page's date); this record is of its end-to-end rerun with the oracle comparisons."
