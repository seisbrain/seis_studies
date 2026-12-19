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
export SEISBENCH_CACHE_ROOT="${SEISBENCH_CACHE_ROOT:-$PWD/data/seisbench}"

bash scripts/00_fetch_data.sh          # downloads data/ (skips what is there)
$PY scripts/01_picks.py
$PY scripts/02_catalog.py
$PY scripts/03_compare.py
$PY scripts/04_figures.py

$PY scripts/repro/b_bre_clipping.py

# The oracles, each on the inputs its seis stage got: SeisBench itself for the picks, PyOcto 0.2.2
# (pip install pyocto==0.2.2) for the association, the original Hypoinverse 1.41 for the location,
# GrowClust for the relocation, HASH v1.2 for the mechanisms, ObsPy for the response removal and
# the Wood-Anderson records, and SourceSpec 1.8 (pip install sourcespec==1.8) for the local
# magnitudes and the moment magnitude; the acceptance on the originals' results; and ObsPy's
# template match on every correlation delay the relocation used (no original program).
# SEIS_BIN_DIR is the folder of the original programs that seis's scripts/build_reference.sh builds;
# SEIS_SOURCE is that seis checkout, whose Hypoinverse sources 41_ rebuilds with room for the
# study's 61-layer model and whose GrowClust sources 42_ builds in double precision, an experiment
# (REPRODUCE.md).
# After the seis scripts: each oracle script first checks that its copy of the seis step reproduces
# the results this run wrote, then runs the original on the same inputs.
# First, that the installed oracles are the versions environment.json records.
$PY -c 'from importlib.metadata import version
want = {"seisbench": "0.13.0", "pyocto": "0.2.2", "obspy": "1.5.2", "sourcespec": "1.8"}
got = {k: version(k) for k in want}
assert got == want, got'
$PY scripts/40_oracle_seisbench.py      # results/oracle_picks.csv, oracle_seisbench.json
bash scripts/41_build_hyp2000.sh        # build/hypoinverse/: hyp2000 with NLYR 20 (as built) and 64
bash scripts/42_build_growclust_f64.sh  # build/growclust_f64/: GrowClust in double precision
$PY scripts/43_oracle_catalog.py        # results/oracle_catalog.json and its tables
$PY scripts/44_oracle_magnitudes.py     # results/oracle_magnitudes.json and its tables
$PY scripts/45_oracle_acceptance.py     # results/oracle_acceptance.json, fig/oracle_relative.*
$PY scripts/46_oracle_delays.py         # results/oracle_delays.csv|json: ObsPy checks every lag

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/, staged or not, with no new files (tools/check_committed.py). A rerun on the study's
# own seis commit must reproduce them all (CONTRIBUTING.md, "Running a study"). The run times are
# wall-clock times; the picks' and assignments' resource ids are random (uuid4) and the picks'
# creation times the wall clock, so they are compared only for their links.
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed 'stages.json:seconds.*' --timed picking.csv:seconds \
    --random picks.csv:resource_id --random picks.csv:creation_time --random assignments.csv:resource_id
fi

# Last: record the environment. Add --program "NAME=VERSION" for every
# reference program the study ran (SourceSpec=1.8, ...).
ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
  --program "PyOcto=0.2.2" --program "Hypoinverse=1.41" --program "GrowClust=53226cf" --program "HASH=1.2" \
  --program "ObsPy=1.5.2" --program "SourceSpec=1.8" \
  --note "SeisBench, the oracle of the picks, is the package in packages. Hypoinverse 1.41: hyp2000 rebuilt from seis's vendored sources with NLYR=64 in common.inc (the original holds 20 layers, the study's model has 61), otherwise as seis's scripts/build_reference.sh builds it. GrowClust and HASH: as seis's scripts/build_reference.sh builds them (HASH as hash_seis). The study itself ran on 2026-12-17 (the page's date), in 56 s without the oracles; this record is of its end-to-end rerun with the oracle comparisons."
