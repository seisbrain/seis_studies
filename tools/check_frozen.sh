#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Fail when a page with code cells has no frozen results in _freeze/: the site
# build must reuse what the study's machine computed and never execute code.
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
for page in index.qmd studies/*/index.qmd; do
  case $page in studies/_*) continue ;; esac
  if grep -Eq '^[[:space:]]*```+[[:space:]]*\{(python|r|julia|ojs|bash)' "$page"; then
    frozen="_freeze/${page%.qmd}/execute-results/html.json"
    if [ ! -f "$frozen" ]; then
      echo "$page has code cells but no $frozen: render it where the study ran, and commit _freeze/" >&2
      status=1
    fi
  fi
done
exit $status
