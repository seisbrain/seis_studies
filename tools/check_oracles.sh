#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Every study compares its results with the original programs, the oracles
# (CONTRIBUTING.md, "Oracles"), in collapsed callouts:
#
#   ::: {.callout-note .oracle collapse="true"}
#   ## Oracle: <program and version> (<verdict>)
#
# Fail when
# - a study's index.qmd has no .oracle callout and is not listed in
#   tools/oracles-pending.txt;
# - an .oracle callout is not collapsed, or its title (the first line in it)
#   does not start with "## Oracle:";
# - the list names a study that does not exist, or one that has its oracle
#   callouts now.
# Examples in fenced code blocks do not count.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob  # for studies/*/index.qmd
list=tools/oracles-pending.txt
status=0
fail() { echo "$*" >&2; status=1; }

# The listed studies: one folder per line; "#" starts a comment. (No arrays
# or mapfile: macOS runs this with bash 3.2.)
pending() {
  [ -f "$list" ] || return 0
  sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$list"
}
listed() { pending | grep -qxF -- "$1"; }

# callouts FILE: one line per .oracle callout, "<line><TAB><problem>", with
# an empty problem for a good one.
callouts() {
  awk '
    /^[[:space:]]*(```|~~~)/ { code = !code; next }
    code { next }
    open && /^[[:space:]]*$/ { next }
    open {
      problem = ""
      if ($0 !~ /^## Oracle:/) problem = "its title (the first line in it) does not start with \"## Oracle:\""
      if (!collapsed) problem = (problem ? problem "; " : "") "it is not collapsed (collapse=\"true\")"
      print start "\t" problem
      open = 0
      next
    }
    /^:::+[[:space:]]*[{]/ && /[{][^}]*[.]oracle([[:space:]}]|$)/ {
      open = 1; start = NR
      collapsed = ($0 ~ /collapse="?true"?/)
    }
    END { if (open) print start "\tit is empty" }
  ' "$1"
}

for page in studies/*/index.qmd; do
  study=${page%/index.qmd}
  case ${study#studies/} in _* | .*) continue ;; esac
  found=$(callouts "$page")
  if [ -z "$found" ]; then
    listed "$study" || fail "$page has no oracle callout: compare its results with the original programs (CONTRIBUTING.md, \"Oracles\"), or list $study in $list with the reason"
    continue
  fi
  if listed "$study"; then fail "$study has its oracle callouts now: remove it from $list"; fi
  while IFS="$(printf '\t')" read -r line problem; do
    [ -z "$problem" ] || fail "$page:$line: an oracle callout where $problem"
  done <<EOF
$found
EOF
done
while IFS= read -r study; do
  [ -f "$study/index.qmd" ] || fail "$list names $study, which has no index.qmd"
done < <(pending)
exit $status
