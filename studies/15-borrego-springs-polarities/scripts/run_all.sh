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
$PY scripts/01_mechanisms.py
$PY scripts/02_figures.py

# The oracle: the original HASH v1.2 on the same inputs. SEIS_BIN_DIR is the folder of the original
# programs that seis's scripts/build_reference.sh builds (hash_seis, REPRODUCE.md). The polarities
# have no oracle (seis writes Pugh et al. 2016 from the paper's equations, and has no oracle for
# it); 41_ evaluates the equations independently instead.
# After the seis scripts: each oracle script first checks that its copy of the seis step reproduces
# the results this run wrote, then runs the original on the same inputs.
$PY scripts/40_oracle_hash.py           # results/oracle_*.csv|json
$PY scripts/41_polarity_check.py        # results/oracle_polarity_check.csv|json
$PY scripts/42_oracle_figures.py        # fig/oracle_rotations.*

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
  --program "HASH=1.2" \
  --note "HASH 1.2: hash_seis, HASH v1.2's subroutines with seis's include files (larger takeoff tables, 1,000 picks), built by seis's scripts/build_reference.sh at bbe14a0 with -O3, without the per-file flags of seis PR #47 (a build with them gave byte-identical output on all 33 calls of scripts/40_oracle_hash.py, REPRODUCE.md)."
