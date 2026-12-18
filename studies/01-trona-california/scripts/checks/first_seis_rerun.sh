#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Step 1 of the separation in "Changes since the previous run": run the first run's
# scripts with the first run's seis on this run's download, through the relocation and
# HASH on the GrowClust locations. Not part of run_all.sh: it needs seis db759e8 in an
# environment of its own, installed from git so that its metadata records the commit:
#
#   python -m venv OLD_ENV
#   OLD_ENV/bin/pip install "seis @ git+https://github.com/seisbrain/seis@db759e8a87c8ca63e596c5dc0a56d94a13b28b99"
#   git -C SEIS_STUDIES archive cc0e0e5 studies/01-trona-california/scripts | tar -x -C OLD
#   ln -s "$PWD/data" OLD/studies/01-trona-california/data
#   OLD_PYTHON=OLD_ENV/bin/python bash scripts/checks/first_seis_rerun.sh OLD/studies/01-trona-california
#
# Then scripts/checks/separate_causes.sh.
set -euo pipefail
OLD_COMMIT=db759e8a87c8ca63e596c5dc0a56d94a13b28b99
dir=${1:?usage: first_seis_rerun.sh OLD_STUDY_DIR}
[[ -f $dir/scripts/01_read_events.py && -d $dir/data ]] || { echo "$dir: not a study folder with scripts/ and data/" >&2; exit 1; }
[[ -x ${OLD_PYTHON:?set OLD_PYTHON to the python of the db759e8 environment} ]] || { echo "$OLD_PYTHON: not executable" >&2; exit 1; }
commit=$("$OLD_PYTHON" -I -c 'import json; from importlib import metadata
print(json.loads(metadata.distribution("seis").read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id", ""))')
[[ $commit == "$OLD_COMMIT" ]] || { echo "seis in $OLD_PYTHON is from commit '${commit:-unknown}', not $OLD_COMMIT" >&2; exit 1; }
cd "$dir"
mkdir -p results fig
for step in "01_read_events.py" "04_prepare.py" "05_locate.py" "07_catalog_dt.py" "09_hypodd_ct.py" \
            "10_scsn_mechanisms.py" "13_cc_dt.py" "15_relocate.py 30" "18_relocation_figures.py" \
            "11_hash.py tables_grow scsn" "22_dt_counts.py"; do
  echo "== $step"
  # shellcheck disable=SC2086  # $step holds the script and its arguments
  "$OLD_PYTHON" -I scripts/$step
done
