#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Run the whole study: make the records, find mechanisms and stresses, compare them with the truth,
# draw, then record the environment. scripts/case.py holds all there is to change for another
# stress, network or other errors. A small run: DRAWS=1 bash scripts/run_all.sh
#
#   scripts/run_all.sh          (PYTHON=... chooses the interpreter; default python)
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
SEIS=73e0accf98300280db145df4ac0f8c1b4f865a05
PY="${PYTHON:-python} -I"
mkdir -p data results fig
$PY scripts/seis_used.py $SEIS   # results/seis.json: the commit and the checksum of the seis used; stops if it is another
$PY scripts/00_case.py            # results/case.json: the numbers of the case

# The records are the original hspec96's: SEIS_BIN_DIR is the folder of the programs that seis's
# scripts/build_reference.sh builds (REPRODUCE.md). JOBS is how many of its runs go at once.
$PY scripts/01_records.py         # data/records-*.npz, results/{check.json,first_motions.csv}: stops if a check fails
$PY scripts/10_low_frequencies.py # results/low_frequencies.csv: the records and ISOLA's Green's functions in the band used; stops if they are not good enough
$PY scripts/02_baseline.py        # results/baseline.json: stops if faultless data do not give the truth
$PY scripts/03_mechanisms.py      # results/measured.csv, and the mechanisms (not committed)
$PY scripts/04_stress.py          # results/{stress,halves}.csv
$PY scripts/05_compare.py         # results/{mechanisms,paired,mechanism_errors,stress_accuracy,stress_errors,step,step_paired}.csv
$PY scripts/06_figures.py         # fig/
$PY scripts/07_stated_errors.py   # results/stated_errors.csv: ISOLA's stated errors, with the user's errors taken away
$PY scripts/08_few_or_many.py     # results/few_or_many.csv: ten moment tensors against more mechanisms from first motions

$PY scripts/09_warnings.py        # results/warnings*.csv: whether seis's warnings name the bad results

# The oracles, on the first draw: HASH v1.2 and ISOLA from SEIS_BIN_DIR, pySATSI 0.2.6 from the
# environment whose Python SEIS_PYSATSI_PYTHON names. PROCESSES is how many runs of ISOLA go at once.
$PY scripts/40_oracle_hash.py     # results/oracle_hash*.csv
$PY scripts/41_oracle_isola.py    # results/oracle_isola*.csv
$PY scripts/42_oracle_satsi.py    # results/oracle_{satsi,field}.csv; all three: oracle_tolerances.json

$PY scripts/seis_used.py $SEIS --check  # stops if seis changed during the run

# The seis functions and classes the scripts use, and the papers behind them.
$PY -m seis citations scripts/ --format json --output results/citations.json

# Optional: CHECK_COMMITTED=1 fails unless this run reproduced what is committed in results/ and the
# CSVs of fig/ (tools/check_committed.py; CONTRIBUTING.md, "Running a study").
if [ "${CHECK_COMMITTED:-0}" = 1 ]; then
  CHECK_TOOL=tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || CHECK_TOOL=../../tools/check_committed.py
  [ -f "$CHECK_TOOL" ] || { echo "CHECK_COMMITTED=1 needs a checkout of seis_studies" >&2; exit 1; }
  $PY "$CHECK_TOOL" --timed seis.json:compiled_module_sha256  # another build of the same commit has another
fi

ENV_TOOL=tools/environment.py
[ -f "$ENV_TOOL" ] || ENV_TOOL=../../tools/environment.py
$PY "$ENV_TOOL" --out environment.json --started "$START" --seis-commit "$SEIS" \
  --program "hspec96=3.30" --program "HASH=1.2" --program "ISOLA=BaBoo-2024" --program "pySATSI=0.2.6"
