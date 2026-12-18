#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Fetch every dataset the study reads into data/<name> (see data/SOURCE.md). A dataset
# whose folder exists is skipped; each download goes to data/.<name>.part first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python} -I"
mkdir -p data
fetch() {  # fetch NAME SCRIPT [SCRIPT...]: run each script with the target folder
  local name=$1; shift
  [ -d "data/$name" ] && return 0
  rm -rf "data/.$name.part"
  for s in "$@"; do $PY "scripts/$s" "data/.$name.part"; done
  mv "data/.$name.part" "data/$name"
}
fetch lahabra-pipeline fetch_lahabra_pipeline.py fetch_lahabra_pipeline_hn.py
fetch seisbench fetch_seisbench.py
PYTHON="${PYTHON:-python}" bash scripts/fetch_examples.sh data hash
