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
$PY scripts/02_catalog_summary.py       # results/catalog_summary.json, fig/catalog_summary.{png,dark.png,csv}

# The oracles: the original programs on the same inputs (CONTRIBUTING.md, "Oracles"), from 40_,
# after the seis scripts. SEIS_BIN_DIR is the folder of the programs seis's
# scripts/build_reference.sh builds. Each oracle script first checks that its copy of the seis step
# reproduces the results this run wrote.
# $PY scripts/40_oracle_hypoinverse.py  # results/oracle_*.csv|json, fig/oracle_*

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails if this run changed a committed file in results/ (staged or not).
# A rerun on the study's own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"),
# except wall-clock times: if a seis step records timings, list those JSON files of results/ in TIMED
# and their keys in TIMED_KEYS, and they are compared without them (as study 16 does).
TIMED=""       # e.g. "summary.json waveforms.json"
TIMED_KEYS=""  # e.g. "seconds correlation_s"
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  git rev-parse --git-dir > /dev/null 2>&1 || { echo "CHECK_COMMITTED=1 needs a git checkout" >&2; exit 1; }
  exclude=()
  for name in $TIMED; do exclude+=(":(exclude)results/$name"); done
  git diff --exit-code --stat HEAD -- results/ ${exclude[@]+"${exclude[@]}"} \
    || { echo "results/ differs from the committed results" >&2; exit 1; }
  if [ -n "$TIMED" ]; then
    TIMED="$TIMED" TIMED_KEYS="$TIMED_KEYS" $PY - <<'PYCHECK' || { echo "results/ differs from the committed results" >&2; exit 1; }
import json
import os
import subprocess
import sys

keys = set(os.environ["TIMED_KEYS"].split())


def timeless(x):
    if isinstance(x, dict):
        return {k: timeless(v) for k, v in x.items() if k not in keys}
    return [timeless(v) for v in x] if isinstance(x, list) else x


for name in os.environ["TIMED"].split():
    committed = subprocess.run(["git", "show", f"HEAD:./results/{name}"], capture_output=True, text=True, check=True)
    with open(f"results/{name}") as f:
        if timeless(json.loads(committed.stdout)) != timeless(json.load(f)):
            sys.exit(f"results/{name} differs from the committed file beyond its wall-clock times")
PYCHECK
  fi
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program (an original binary) the study ran.
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START"
