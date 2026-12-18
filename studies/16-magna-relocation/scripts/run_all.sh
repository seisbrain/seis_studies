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

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/. A rerun on
# the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"), except
# the wall-clock times that scripts/01_relocate.py records (correlation_s in waveforms.json and
# seconds in summary.json): those two files are compared without them.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  git rev-parse --git-dir > /dev/null 2>&1 || { echo "CHECK_COMMITTED=1 needs a git checkout" >&2; exit 1; }
  git diff --exit-code --stat HEAD -- results/ ':(exclude)results/waveforms.json' ':(exclude)results/summary.json' \
    || { echo "results/ differs from the committed results" >&2; exit 1; }
  $PY - <<'PYCHECK' || { echo "results/ differs from the committed results" >&2; exit 1; }
import json
import subprocess
import sys


def timeless(x):
    if isinstance(x, dict):
        return {k: timeless(v) for k, v in x.items() if k not in ("correlation_s", "seconds")}
    return [timeless(v) for v in x] if isinstance(x, list) else x


for name in ("waveforms.json", "summary.json"):
    committed = subprocess.run(["git", "show", f"HEAD:./results/{name}"], capture_output=True, text=True, check=True)
    with open(f"results/{name}") as f:
        if timeless(json.loads(committed.stdout)) != timeless(json.load(f)):
            sys.exit(f"results/{name} differs from the committed file beyond its wall-clock times")
PYCHECK
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "GrowClust=53226cf" --program "HypoDD=2.1b"
