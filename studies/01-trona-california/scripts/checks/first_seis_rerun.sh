#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Separate the data change from the seis change ("Changes since the previous run"): run
# the first run's scripts with the first run's seis on this run's download, through the
# relocation and HASH on the GrowClust locations. Not part of run_all.sh: it needs seis
# db759e8 in an environment of its own.
#
#   git -C SEIS_STUDIES archive cc0e0e5 studies/01-trona-california/scripts | tar -x -C OLD
#   ln -s "$PWD/data" OLD/studies/01-trona-california/data
#   OLD_PYTHON=/path/to/python-with-seis-db759e8 bash scripts/checks/first_seis_rerun.sh OLD/studies/01-trona-california
#
# The numbers it gives are in results/first_seis_rerun.json.
set -u
cd "$1"
R="${OLD_PYTHON:?set OLD_PYTHON} -I"
mkdir -p results fig
for step in "01_read_events.py" "04_prepare.py" "05_locate.py" "07_catalog_dt.py" "09_hypodd_ct.py" \
            "10_scsn_mechanisms.py" "13_cc_dt.py" "15_relocate.py 30" "18_relocation_figures.py" \
            "11_hash.py tables_grow scsn" "22_dt_counts.py"; do
  echo "== $step"
  $R scripts/$step || echo "FAILED $step"
done
