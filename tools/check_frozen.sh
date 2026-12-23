#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# The site build must reuse what each study's machine computed and never
# execute a study's code. Fail when
# - _quarto.yml does not freeze execution, quotes a key, or runs scripts or
#   filters other than the site's own tools/quarto/*.lua;
# - a _metadata.yml, an _extensions folder or a Lua file is under studies/;
# - a page's front matter has a key other than title, finding, subtitle,
#   description, region, programs, synthetic and toc (so no filters, engine, execute,
#   freeze or format);
# - a page has code cells or inline expressions but no valid frozen result in
#   _freeze/ (jq checks the JSON; no Python runs here).
# This keeps the promise that pages show what ran on the study's machine; the
# pages workflow also makes every interpreter a failing stub.
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
fail() { echo "$*" >&2; status=1; }

grep -Eq '^[[:space:]]+freeze:[[:space:]]*true[[:space:]]*$' _quarto.yml || fail "_quarto.yml must set execute: freeze: true"
grep -Eq '^[[:space:]]*(-[[:space:]]*)?["'"'"']' _quarto.yml && fail "_quarto.yml: quoted keys or items are not allowed"
# Every script or filter that the project runs: list items or inline values of
# pre-render, post-render, filters and shortcodes
awk '
  /^[[:space:]]*(pre-render|post-render|filters|shortcodes)[[:space:]]*:/ {
    key = 1; indent = match($0, /[^ ]/)
    value = $0; sub(/^[^:]*:[[:space:]]*/, "", value)
    if (value != "") print value
    next
  }
  key && /^[[:space:]]*(#.*)?$/ { next }  # blank lines and comments in a list
  key && /^[[:space:]]*-/ && match($0, /[^ ]/) >= indent { v = $0; sub(/^[[:space:]]*-[[:space:]]*/, "", v); print v; next }
  { key = 0 }
' _quarto.yml | while IFS= read -r script; do
  case $script in
    tools/quarto/*.lua) ;;
    *) echo "_quarto.yml runs $script; only tools/quarto/*.lua may run" >&2; echo x ;;
  esac
done | grep -q x && status=1
while IFS= read -r -d '' found; do
  fail "$found: studies may not carry _metadata.yml, extensions or Lua; the site's own are in _quarto.yml and tools/quarto/"
done < <(find studies index.qmd \( -name '_metadata.yml' -o -name '_extensions' -o -name '*.lua' \) -print0)
allowed='^(title|finding|subtitle|description|region|programs|synthetic|toc)[[:space:]]*:'

for page in index.qmd studies/*/index.qmd; do
  case $page in studies/_*) continue ;; esac
  front=$(awk 'NR == 1 && /^---[[:space:]]*$/ { inside = 1; next } inside && /^---[[:space:]]*$/ { exit } inside { print }' "$page")
  # Top-level keys: lines that are not indented, list items or comments
  if grep -Ev '^([[:space:]]|-|#|$)' <<<"$front" | grep -Evq "$allowed"; then
    fail "$page: front matter may set only title, finding, subtitle, description, region, programs, synthetic and toc"
  fi
  # Code cells (```{python}, ```{r}, ... but not raw ```{=html}) and inline
  # expressions (`{python} x`, `r x`).
  if grep -Eq '^[[:space:]]*```+[[:space:]]*\{[[:space:]]*[A-Za-z]' "$page" ||
     grep -Eq '`\{[A-Za-z]+\}[[:space:]]|`r[[:space:]]' "$page"; then
    frozen="_freeze/${page%.qmd}/execute-results/html.json"
    if [ ! -s "$frozen" ]; then
      fail "$page has executable code but no $frozen: render it where the study ran, and commit _freeze/"
    elif ! jq -e -s 'length == 1 and (.[0] | (.hash | type == "string") and (.result.markdown | type == "string")
                  and (.result.supporting | type == "array"))' "$frozen" >/dev/null 2>&1; then
      fail "$frozen is not a valid frozen result"
    fi
  fi
done
exit $status
