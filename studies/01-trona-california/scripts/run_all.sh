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

# The oracles, each on the inputs its seis step got (REPRODUCE.md). SEIS_BIN_DIR is the folder of
# the original programs that seis's scripts/build_reference.sh builds (with SEIS_HYPODD=ON), and
# SEIS_SOURCE that seis checkout, from whose vendored sources three programs are built here:
# hyp2000 and GrowClust in double precision (experiments, not oracles), and HASH's hash_seis with
# the two per-file flags of seis#47 (the HASH oracle). SourceSpec 1.8 is a Python package. Each
# oracle script first checks that its copy of the seis step reproduces what this run wrote.
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-double/
bash scripts/43_build_hash.sh            # build/hash/
bash scripts/47_build_growclust_f64.sh   # build/growclust_f64/
$R scripts/40_oracle_hypoinverse.py     # Hypoinverse
$R scripts/41_oracle_nonlinloc.py       # NonLinLoc, M >= 1.5
$R scripts/42_oracle_delays.py          # ObsPy and SciPy: correlation delays, SLA families
$R scripts/44_oracle_hash.py            # HASH, the three runs of 11_hash.py
$R scripts/45_oracle_hypodd.py          # ph2dt and hypoDD
$R scripts/46_oracle_sourcespec.py      # SourceSpec and ObsPy
$R scripts/48_oracle_growclust.py       # GrowClust, without the bootstrap
$R scripts/49_oracle_polarity.py        # Pugh et al.'s equations in numpy

# Drop generated working tables after all comparisons.
if [[ ${KEEP_TABLES:-0} != 1 ]]; then
  $R scripts/26_cleanup.py
fi

# The seis functions and classes the scripts use, and the papers behind them.
$R -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). The values listed are
# wall-clock times.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $R "$CHECK_TOOL" --timed input.json:seconds --timed cc_summary.json:seconds --timed settings.json:seconds \
    --timed pairs.json:seconds --timed nll_compare.json:seconds --timed source_summary.json:response_seconds \
    --timed relocation_summary.json:grow_seconds --timed relocation_summary.json:hypodd_seconds
fi

# Last: record the environment (tools/environment.py sits beside scripts/ in
# reproduce.zip, and at the root of the seis_studies repository).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$R "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07" --program "GrowClust=53226cf" --program "HypoDD=2.1b" \
  --program "HASH=1.2" --program "SourceSpec=1.8" --program "ObsPy=1.5.2" \
  --note "Oracle builds, conda-forge gcc and gfortran 15.3, by seis's build_reference.sh with SEIS_HYPODD=ON: hyp2000 of Hypoinverse 1.41 (CMake Release, -O3 -std=legacy -fallow-argument-mismatch), NonLinLoc 7.1.07 (upstream commit 3eb0c1e, unmodified; -O3 -DNDEBUG), GrowClust as seis vendors it (upstream commit 53226cf; -O3 -mcmodel=medium) and hypoDD of HypoDD 2.1b (upstream commit fb40407; the build changes nothing in the source but its array dimensions). HASH v1.2: hash_seis, rebuilt by scripts/43_build_hash.sh from seis's vendored sources with seis's Release flags and the per-file flags of seis#47 (-fno-automatic for fmamp_subs.f, -finit-integer=1 for uncert_subs.f). Experiments, not oracles: hyp2000 with -freal-4-real-8 (scripts/39_build_hyp2000_double.sh), GrowClust with -fdefault-real-8 -fdefault-double-8 (scripts/47_build_growclust_f64.sh), and hypoDD with -fdefault-real-8 -fdefault-double-8 added (HYPODD_F64_BIN_DIR); seis on the files the wrapper wrote for hypoDD. The relocation oracle writes GrowClust's input files in full (%.17g: positions, elevations, velocity model, differential times and coefficients) through an in-memory copy of seis.test.reference.growclust.core.write_inputs (bbe14a0's rounds them; asserted; seis#55 writes them in full since). SourceSpec 1.8 (with six) was installed without its dependencies. The study itself ran on 2026-12-17 (the page's date); this record is of its end-to-end rerun with the oracle comparisons."
