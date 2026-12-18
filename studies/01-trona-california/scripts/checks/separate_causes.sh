#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Step 2 of the separation in "Changes since the previous run", run from the study folder
# with this run's seis. It needs:
#   - this run's working tables in results/: KEEP_TABLES=1 bash scripts/run_all.sh
#   - the first run's pipeline on this download: scripts/checks/first_seis_rerun.sh OLD
#   - the first run's results: git -C SEIS_STUDIES archive cc0e0e5 studies/01-trona-california/results | tar -x -C FIRST
#
#   bash scripts/checks/separate_causes.sh OLD/studies/01-trona-california/results \
#       FIRST/studies/01-trona-california/results WORK
#
# It runs GrowClust alone on all eight mixes of the two pipelines' starting locations,
# catalog times and correlations, and on each pipeline's inputs less 600 random catalog
# rows (seeds 0-2), into WORK, then writes results/first_seis_rerun.json.
set -euo pipefail
old=${1:?usage: separate_causes.sh OLD_RESULTS FIRST_RESULTS WORK}
first=${2:?usage: separate_causes.sh OLD_RESULTS FIRST_RESULTS WORK}
work=${3:?usage: separate_causes.sh OLD_RESULTS FIRST_RESULTS WORK}
for f in tables_hypo dt_ct.pkl dt_cc.pkl dt_cc_null.pkl; do
  [[ -e results/$f ]] || { echo "results/$f missing: run run_all.sh with KEEP_TABLES=1 first" >&2; exit 1; }
  [[ -e $old/$f ]] || { echo "$old/$f missing: run first_seis_rerun.sh first" >&2; exit 1; }
done
[[ -f $first/relocation_summary.json ]] || { echo "$first: not the first run's results" >&2; exit 1; }
R="${PYTHON:-python} -I"
mkdir -p "$work"
src() { if [[ $1 == N ]]; then echo results; else echo "$old"; fi; }
for mix in OOO NOO ONO OON NNO NON ONN NNN; do
  echo "== mix $mix (locations, catalog times, correlations; N this run, O the first pipeline)"
  $R scripts/checks/growclust_inputs.py "$work/mix_$mix.json" "$(src "${mix:0:1}")" "$(src "${mix:1:1}")" "$(src "${mix:2:1}")"
done
for p in NNN OOO; do
  for seed in 0 1 2; do
    echo "== $p less 600 catalog rows, seed $seed"
    d=$(src "${p:0:1}")
    $R scripts/checks/growclust_inputs.py "$work/drop_${p}_$seed.json" "$d" "$d" "$d" 600 "$seed"
  done
done
$R scripts/checks/first_seis_summary.py "$old" "$first" "$work" results/first_seis_rerun.json
