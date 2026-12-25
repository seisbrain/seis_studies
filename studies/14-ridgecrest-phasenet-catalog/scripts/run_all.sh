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
export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)
$PY scripts/01_pick.py
$PY scripts/02_catalog.py
$PY scripts/03_figures.py

# The oracles, each on the inputs its seis stage got: SeisBench itself for the picks, PyOcto 0.2.2
# (pip install pyocto==0.2.2) for the association, and the original Hypoinverse 1.41 for the location.
# SEIS_BIN_DIR is the folder of the original programs that seis's scripts/build_reference.sh builds;
# SEIS_SOURCE is that seis checkout, whose Hypoinverse sources 41_ rebuilds with room for the
# study's 61-layer model (REPRODUCE.md).
# After the seis scripts: each oracle script first checks that its copy of the seis step reproduces
# the results this run wrote, then runs the original on the same inputs.
$PY scripts/40_oracle_seisbench.py      # results/oracle_picks.csv, oracle_seisbench.json
bash scripts/41_build_hyp2000.sh        # build/hypoinverse/: hyp2000 with NLYR 20 (as built), 64, and 64 in double precision
$PY scripts/42_oracle_catalog.py        # results/oracle_*.csv|json
$PY scripts/43_oracle_figures.py        # fig/oracle_activity.*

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
  $PY "$CHECK_TOOL" --timed summary.json:association_s --timed summary.json:location_s \
    --timed waveforms.json:read_s --timed waveforms.json:model_and_pick_s
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" \
  --program "PyOcto=0.2.2" --program "Hypoinverse=1.41" \
  --note "SeisBench, the oracle of the picks, is the package in packages. Hypoinverse 1.41: hyp2000 rebuilt from seis's vendored sources with NLYR=64 in common.inc (the original holds 20 layers, the study's model has 61), otherwise as seis's scripts/build_reference.sh builds it."
