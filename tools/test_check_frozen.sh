#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_frozen.sh passes on the repository and fails on each executable page.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash "$root/tools/check_frozen.sh"

page() {  # page <front matter lines> <body>: a fresh copy with one study page
  rm -rf "$work/site"
  mkdir -p "$work/site/tools" "$work/site/studies/01-x"
  cp "$root/_quarto.yml" "$work/site/"
  cp "$root/tools/check_frozen.sh" "$work/site/tools/"
  printf 'Landing\n' > "$work/site/index.qmd"
  printf -- '---\ntitle: x\n%s---\n\n%s\n' "$1" "$2" > "$work/site/studies/01-x/index.qmd"
}
expect_fail() {
  if bash "$work/site/tools/check_frozen.sh" 2>/dev/null; then echo "not refused: $1" >&2; exit 1; fi
}

page "" "Plain text."
bash "$work/site/tools/check_frozen.sh"
page "" $'```{python}\n1\n```';            expect_fail "code cell"
page "" 'Inline `{python} 1 + 1` value.';  expect_fail "inline Python"
page "" 'Inline `r 1 + 1` value.';         expect_fail "inline R"
page $'freeze: false\n' "Text.";           expect_fail "page freeze"
page $'engine: jupyter\n' "Text.";         expect_fail "page engine"
page $'execute:\n  enabled: true\n' "Text."; expect_fail "page execute"
page $'"engine": jupyter\n' "Text.";      expect_fail "quoted key"
page $'filters:\n  - x.lua\n' "Text.";  expect_fail "page filter"
page $'format:\n  html:\n    filters: [x.lua]\n' "Text."; expect_fail "page format"
page $'programs:\n  - HASH\nregion: x\n' "Text."; bash "$work/site/tools/check_frozen.sh"
page $'finding: "It works."\n' "Text."; bash "$work/site/tools/check_frozen.sh"
page "" "Text."; : > "$work/site/studies/01-x/f.lua"; expect_fail "Lua in a study"
page "" "Text."; mkdir -p "$work/site/studies/01-x/_extensions"; expect_fail "study extensions"
page "" "Text."; printf 'freeze: false\n' > "$work/site/studies/_metadata.yml"; expect_fail "_metadata.yml"
page "" $'```{python}\n1\n```'
mkdir -p "$work/site/_freeze/studies/01-x/index/execute-results"
: > "$work/site/_freeze/studies/01-x/index/execute-results/html.json"; expect_fail "empty frozen result"
printf '{"hash": "x"' > "$work/site/_freeze/studies/01-x/index/execute-results/html.json"; expect_fail "corrupt frozen result"
printf '{"hash": "x", "result": {"markdown": "1"}}' > "$work/site/_freeze/studies/01-x/index/execute-results/html.json"; expect_fail "no supporting list"
printf '{}\n{"hash": "x", "result": {"markdown": "1", "supporting": []}}' > "$work/site/_freeze/studies/01-x/index/execute-results/html.json"; expect_fail "two JSON documents"
# A frozen result as Quarto 1.11.9 writes it (fields it reads when defrosting)
printf '{"hash": "x", "result": {"engine": "jupyter", "markdown": "1", "supporting": [], "filters": [], "includes": {}}}' > "$work/site/_freeze/studies/01-x/index/execute-results/html.json"
bash "$work/site/tools/check_frozen.sh"
awk '{ sub(/freeze: true/, "freeze: auto"); print }' "$root/_quarto.yml" > "$work/site/_quarto.yml"; expect_fail "freeze auto"
page "" "Text."; awk '{ print } /^  post-render:/ { print "    - run.py" }' "$root/_quarto.yml" > "$work/site/_quarto.yml"; expect_fail "post-render script"
page "" "Text."; awk '{ print } /^  render:/ { r = 1 } /^  post-render:/ { print "  pre-render: tools/quarto/x.ts" }' "$root/_quarto.yml" > "$work/site/_quarto.yml"; expect_fail "pre-render script"
page "" "Text."; printf 'filters:\n  - other.lua\n' >> "$work/site/_quarto.yml"; expect_fail "project filter"
page "" "Text."; awk '{ print } /^filters:/ { print "  # a comment"; print ""; print "  - other.lua" }' "$root/_quarto.yml" > "$work/site/_quarto.yml"; expect_fail "filter after a comment"
page "" "Text."; printf '"execute":\n  freeze: false\n' >> "$work/site/_quarto.yml"; expect_fail "quoted project key"
echo "check_frozen.sh: all cases behave"
