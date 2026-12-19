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
# programs that seis's scripts/build_reference.sh builds (hash_seis); SEIS_SOURCE is that seis
# checkout, whose HASH sources build HASH's own sample drivers (REPRODUCE.md).
# After the seis scripts: each oracle script first checks that its copy of the seis step reproduces
# the results this run wrote, then runs the original on the same inputs.
bash scripts/40_build_hash_drivers.sh  # build/hash/: v1.2's sample drivers and hash_seis, -O3 and -O0
$PY scripts/41_oracle_hash.py           # results/oracle_*.csv|json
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
  --program "HASH=1.2" --program "HASH-seis-tables=1.2-modified" \
  --note "HASH 1.2: rebuilt from seis's vendored sources with v1.2's vel.inc and param.inc put back (rot.inc keeps seis's 2-degree grid); HASH-seis-tables: hash_seis with seis's modified include files (larger takeoff tables, 1,000 picks). Both built with -O3 and -O0, plus a diagnostic copy of hash_driver3 that prints its first trial's rays. None of these builds has the per-file flags seis PR #47 added later (fmamp_subs.f -fno-automatic, uncert_subs.f -finit-integer=1); the v1.2 sample drivers and hash_seis built with them (-O3) print the same in the runs REPRODUCE.md lists."
