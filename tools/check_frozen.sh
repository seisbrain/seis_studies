#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# The site build must reuse what each study's machine computed and never
# execute code. Fail when
# - _quarto.yml does not freeze execution, or a page or _metadata.yml sets its
#   own freeze, execute, engine, jupyter or knitr options;
# - a page has code cells or inline expressions but no valid frozen result in
#   _freeze/ (jq checks the JSON; no Python runs here).
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
fail() { echo "$*" >&2; status=1; }

grep -Eq '^[[:space:]]+freeze:[[:space:]]*true[[:space:]]*$' _quarto.yml || fail "_quarto.yml must set execute: freeze: true"
overrides='^[[:space:]]*(freeze|execute|engine|jupyter|knitr|server)[[:space:]]*:'
while IFS= read -r -d '' meta; do
  fail "$meta: a _metadata.yml could change execution; put options in _quarto.yml"
done < <(find . -name '_metadata.yml' -not -path './.git/*' -not -path './_site/*' -print0)

for page in index.qmd studies/*/index.qmd; do
  case $page in studies/_*) continue ;; esac
  front=$(awk 'NR == 1 && /^---[[:space:]]*$/ { inside = 1; next } inside && /^---[[:space:]]*$/ { exit } inside { print }' "$page")
  if grep -Eq "$overrides" <<<"$front"; then
    fail "$page sets execution options in its front matter; only _quarto.yml may"
  fi
  # Code cells (```{python}, ```{r}, ... but not raw ```{=html}) and inline
  # expressions (`{python} x`, `r x`).
  if grep -Eq '^[[:space:]]*```+[[:space:]]*\{[[:space:]]*[A-Za-z]' "$page" ||
     grep -Eq '`\{[A-Za-z]+\}[[:space:]]|`r[[:space:]]' "$page"; then
    frozen="_freeze/${page%.qmd}/execute-results/html.json"
    if [ ! -s "$frozen" ]; then
      fail "$page has executable code but no $frozen: render it where the study ran, and commit _freeze/"
    elif ! jq -e '(.hash | type == "string") and (.result.markdown | type == "string")' "$frozen" >/dev/null 2>&1; then
      fail "$frozen is not a valid frozen result"
    fi
  fi
done
exit $status
