#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: fetch, pick, associate, locate, compare, check, draw, then record the environment.
# A small run, two hours of the first day (REPRODUCE.md): DAYS=2020-02-09 HOURS=7-9 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
#
# SEIS_BIN_DIR is the folder of the original programs (REPRODUCE.md).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
SEIS_COMMIT=a219e1a8ab4a55d155a98b1d5be333e79ff5ba1f  # the seis that is installed
mkdir -p data results fig

$PY scripts/01_fetch.py      # data/{stations.xml,figshare,catalogs,model_events,records}/: skips what is there
$PY scripts/02_pick.py       # data/measured/picks/, results/{pickers,warnings_picks}.csv
$PY scripts/03_associate.py  # data/measured/events/, results/{chance,min_picks}.csv
$PY scripts/04_locate.py     # data/measured/{located/,correlations_DAY.parquet}
$PY scripts/05_compare.py    # results/{days,ways,min_picks_after,losses,by_magnitude,published,places,relocated,by_picks}.csv
$PY scripts/06_extra.py      # results/{kept_out,magnitude_shift}.csv
$PY scripts/07_velocity.py   # results/{velocity,velocity_runs}.csv
$PY scripts/08_figures.py    # fig/
$PY scripts/09_held_velocities.py  # results/held_velocities.csv: a fault of seis, repaired since
$PY scripts/10_known_model.py  # results/known_model.csv: made-up times in the published model, inverted like the picks

# The oracles: SeisBench, PyOcto, Hypoinverse, NonLinLoc, GrowClust and HypoDD on the inputs that seis got.
$PY scripts/40_oracles.py    # results/oracles.json

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/ (tools/check_committed.py; CONTRIBUTING.md, "Running a study").
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL"
fi

ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "$SEIS_COMMIT" \
  --program "SeisBench=0.13.0" --program "PyOcto=0.2.2" --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07" \
  --program "GrowClust=53226cf" --program "HypoDD=2.1b" --program "VELEST=ETH-11FEB92"
