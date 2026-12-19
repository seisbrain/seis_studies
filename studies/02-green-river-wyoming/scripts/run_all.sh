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

# The oracles, each on the inputs its seis step got (REPRODUCE.md). SEIS_BIN_DIR is the folder of
# the original programs that seis's scripts/build_reference.sh builds (with SEIS_HYPODD=ON), and
# SEIS_SOURCE that seis checkout, from whose vendored sources three programs are built here:
# hyp2000 in double precision and GrowClust in double precision (experiments, not oracles), and
# HASH's hash_seis with the two per-file flags of seis#47 (the HASH oracle). SeisBench and
# SourceSpec 1.8 are Python packages. Each oracle script first checks that its copy of the seis
# step reproduces what this run wrote, then runs the original on the same inputs.
bash scripts/39_build_hyp2000_double.sh  # build/hyp2000-double/
bash scripts/43_build_hash.sh            # build/hash/
bash scripts/47_build_growclust_f64.sh   # build/growclust_f64/
$PY scripts/40_oracle_hypoinverse.py     # results/oracle_hypoinverse*
$PY scripts/41_oracle_nonlinloc.py       # results/oracle_nonlinloc*
$PY scripts/42_oracle_picks.py           # results/oracle_phasenet.csv, oracle_polarity_check.csv, oracle_picks.json
$PY scripts/44_oracle_hash.py            # results/oracle_hash*
$PY scripts/45_oracle_relocation.py      # results/oracle_delays.csv, oracle_families.csv, oracle_relocation*
$PY scripts/46_oracle_sourcespec.py      # results/oracle_source*

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). The time to read the
# events is a wall-clock time.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed input.json:seconds
fi

# Last: record the environment (tools/environment.py sits beside scripts/ in
# reproduce.zip, and at the root of the seis_studies repository).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "Hypoinverse=1.41" --program "NonLinLoc=7.1.07" --program "GrowClust=53226cf" --program "HypoDD=2.1b" \
  --program "HASH=1.2" --program "SourceSpec=1.8" --program "ObsPy=1.5.2" \
  --note "Oracle builds, conda-forge gcc and gfortran 15.3, by seis's build_reference.sh with SEIS_HYPODD=ON: hyp2000 of Hypoinverse 1.41 (CMake Release, -O3 -std=legacy -fallow-argument-mismatch), NonLinLoc 7.1.07 (upstream commit 3eb0c1e, unmodified; -O3 -DNDEBUG), GrowClust as seis vendors it (upstream commit 53226cf; -O3 -mcmodel=medium) and hypoDD of HypoDD 2.1b (upstream commit fb40407; the build changes nothing in the source but its array dimensions). HASH v1.2: hash_seis, rebuilt by scripts/43_build_hash.sh from seis's vendored sources with seis's Release flags and the per-file flags of seis#47 (-fno-automatic for fmamp_subs.f, -finit-integer=1 for uncert_subs.f). Experiments, not oracles: hyp2000 with -freal-4-real-8 (scripts/39_build_hyp2000_double.sh), GrowClust with -fdefault-real-8 -fdefault-double-8 (scripts/47_build_growclust_f64.sh), and hypoDD with -fdefault-real-8 -fdefault-double-8 added (HYPODD_F64_BIN_DIR); seis on the files the wrapper wrote for hypoDD, and both programs stopped after one iteration. The relocation oracle writes GrowClust's differential times and coefficients in xcordata.txt with %.17g through an in-memory copy of seis.test.reference.growclust.core.write_inputs (bbe14a0's prints %.5f and %.4f; asserted; seis#55 writes them in full since); the printed input is a separate experiment. SeisBench, the oracle of the picks, is in packages; SourceSpec 1.8 (with six) was installed without its dependencies. The study itself ran on 2026-12-17 (the page's date); this record is of its end-to-end rerun with the oracle comparisons."
