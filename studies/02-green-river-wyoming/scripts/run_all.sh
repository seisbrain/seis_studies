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
bash scripts/00_fetch_stations_and_permits.sh
bash scripts/01_download_catalog.sh
bash scripts/02_download_phases.sh
for s in 03_read_events 04_waveform_requests; do
  echo "== $s"
  $PY scripts/$s.py > results/log_$s.txt 2>&1
done
bash scripts/04b_download_waveforms.sh
for s in 05_catalog_summary 06_overview_map 07_hypoinverse 08_nonlinloc 09_location_figures \
         10_hash_uu 11_polarity 12_phasenet 13_source 14_relocation 15_polarity_mechanisms 16_source_collapses \
         17_figures_source_relocation 18_report_checks 19_polarity_unique 20_completeness; do
  echo "== $s"
  $PY scripts/$s.py > results/log_$s.txt 2>&1
done
for r in scripts/repro/*.py; do echo "== $r"; $PY "$r"; done

# Last: record the environment (tools/environment.py sits beside scripts/ in
# reproduce.zip, and at the root of the seis_studies repository).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START"
