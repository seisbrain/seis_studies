#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Reproduce every number and figure from data/. The downloads are 00, 01, 02
# and 04b (with 04c as an optional second worker); each skips files it already
# has. SeisBench fetches the PhaseNet weights on first use. The mine coordinates
# in common.py come from the MSHA and OpenStreetMap queries in data/SOURCE.md.
# Python runs isolated (-I) because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
PY="${PYTHON:-python} -I"
mkdir -p results fig
export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"
if [[ ${OFFLINE:-0} != 1 ]]; then
bash scripts/00_fetch_stations_and_permits.sh
bash scripts/01_download_catalog.sh
bash scripts/02_download_phases.sh
fi
for s in 03_read_events 04_waveform_requests; do
  if [[ ${OFFLINE:-0} == 1 && $s == 04_* ]]; then continue; fi
  echo "== $s"
  $PY scripts/$s.py
done
if [[ ${OFFLINE:-0} != 1 ]]; then bash scripts/04b_download_waveforms.sh; fi
for s in 05_catalog_summary 06_overview_map 07_hypoinverse 08_nonlinloc 09_location_figures \
         10_hash_uu 11_polarity 12_phasenet 13_source 14_relocation 15_polarity_mechanisms 16_source_collapses \
         17_figures_source_relocation 18_report_checks; do
  echo "== $s"
  $PY scripts/$s.py
done

$PY scripts/19_figures.py
$PY scripts/20_acceptance.py
# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Last: record the environment (tools/environment.py sits beside scripts/ in
# reproduce.zip, and at the root of the seis_studies repository).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109"
