#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_figures.sh passes on the repository and on figures drawn for both
# themes, and fails on each missing, orphaned or stale case.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash "$root/tools/check_figures.sh"

site() {  # site <figures...>: a fresh copy with one study holding these files in fig/
  rm -rf "$work/site"
  mkdir -p "$work/site/tools" "$work/site/studies/01-x/fig" "$work/site/studies/_template/fig"
  cp "$root/tools/check_figures.sh" "$work/site/tools/"
  for f in "$@"; do : > "$work/site/studies/01-x/fig/$f"; done
}
check() { bash "$work/site/tools/check_figures.sh"; }
expect_fail() {
  if check 2>/dev/null; then echo "not refused: $1" >&2; exit 1; fi
}
list() { printf '%s\n' "$@" > "$work/site/tools/light-only-figures.txt"; }

site;                                     check  # no figures
site a.png a.dark.png b.svg b.dark.svg;   check
site a.png a.dark.png a.csv;              check  # the plotted data beside a figure
site a.png;                               expect_fail "no dark variant"
site a.png; list "# light only" "studies/01-x/fig/a.png  # reason"; check
site a.dark.png;                          expect_fail "dark variant alone"
site a.png a.dark.png; list studies/01-x/fig/a.png; expect_fail "listed with a dark variant"
site; list studies/01-x/fig/gone.png;     expect_fail "listed but missing"
site a.png; : > "$work/site/studies/_template/fig/t.png"; list studies/01-x/fig/a.png; check  # the template is not published
site A.PNG;                               expect_fail "upper-case extension"
site A.PNG A.dark.PNG;                    check
site; mkdir -p "$work/site/studies/01-x/fig/maps"; : > "$work/site/studies/01-x/fig/maps/m.svg"; expect_fail "figure in a subfolder"
: > "$work/site/studies/01-x/fig/maps/m.dark.svg"; check
echo "check_figures.sh: all cases behave"
