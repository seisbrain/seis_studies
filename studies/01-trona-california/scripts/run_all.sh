#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Reproduce every result and figure from data/. 00_fetch_data.sh runs the queries
# in data/SOURCE.md (catalogs, stations, faults, ruptures) and
# 02b_download_waveforms.sh fetches the waveforms; both skip files they have. Order matters:
# each step reads the previous steps' tables in results/. Python runs isolated
# (-I) because data/ is untrusted.
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
R="${PYTHON:-python} -I"
mkdir -p results fig
if [[ ${OFFLINE:-0} != 1 ]]; then bash scripts/00_fetch_data.sh            # catalogs, stations, faults -> data/
fi
$R scripts/01_read_events.py          # SCEDC QuakeML -> results/tables_scedc
if [[ ${OFFLINE:-0} != 1 ]]; then
$R scripts/02_waveform_requests.py    # dataselect bodies in data/waveform_requests
bash scripts/02b_download_waveforms.sh  # SCEDC dataselect -> data/waveforms/events
fi
$R scripts/03_catalog_summary.py      # counts, Mc, b, bursts; fig/catalog_summary.json
$R scripts/04_prepare.py              # cleaned picks -> results/tables_clean
$R scripts/05_locate.py               # Hypoinverse -> results/tables_hypo
$R scripts/06_compare_locations.py    # vs SCSN; fig/hypo_vs_scsn.json
$R scripts/07_catalog_dt.py           # catalog dt -> results/dt_ct.pkl
$R scripts/09_hypodd_ct.py            # ph2dt pairs -> results/dt_ph2dt.pkl (and a catalog-only HypoDD run)
$R scripts/10_scsn_mechanisms.py      # SCSN mechanisms table
$R scripts/12_nonlinloc.py            # NonLinLoc, M >= 1.5
$R scripts/13_cc_dt.py                # cross-correlation dt + noise null
$R scripts/15_relocate.py 30          # GrowClust (30 bootstrap) and HypoDD -> tables_grow, tables_hdd
$R scripts/18_relocation_figures.py   # maps, sections, comparison
$R scripts/11_hash.py tables_hypo scsn_hypo  # HASH from SCSN polarities on Hypoinverse locations
$R scripts/11_hash.py tables_grow scsn  # HASH from SCSN polarities on GrowClust locations
$R scripts/17_polarity.py tables_grow   # waveform polarities -> tables_wfpol
$R scripts/11_hash.py tables_wfpol wf   # HASH from waveform polarities
$R scripts/20_mechanism_figures.py
$R scripts/21_faulting_style.py         # Frohlich faulting styles, mean P and T axes
$R scripts/22_dt_counts.py               # differential times per relocation program
$R scripts/14_source.py tables_grow     # ML, spectra, Mw, fc, stress drop
$R scripts/19_swarm_cluster.py SLA      # wf.trim_to / wf.cluster on the northern cluster
$R scripts/16_overview_map.py
$R scripts/23_report_checks.py          # sub-areas and other report numbers (reads 11, 14, 15)
$R scripts/24_figures.py
$R scripts/25_acceptance.py

# Drop generated working tables after all comparisons.
if [[ ${KEEP_TABLES:-0} != 1 ]]; then
  $R scripts/26_cleanup.py
fi

# The seis functions and classes the scripts use, and the papers behind them.
$R -m seis citations scripts/ --format json --output results/citations.json

# Last: record the environment (tools/environment.py sits beside scripts/ in
# reproduce.zip, and at the root of the seis_studies repository).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$R "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109"
