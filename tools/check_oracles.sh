#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Every study compares its results with the original programs, the oracles
# (CONTRIBUTING.md, "Oracles"), in collapsed callouts:
#
#   ::: {.callout-note .oracle collapse="true"}
#   ## Oracle: <program> <version> — <verdict>
#
# with one of the verdicts below (VERDICTS), or "## Oracle: none — <reason>",
# in at most 70 characters (counted in bytes, the em dash as one).
#
# Fail when
# - a study's index.qmd has no .oracle callout and is not listed in
#   tools/oracles-pending.txt;
# - an .oracle callout is not a collapsed note (.callout-note and exactly
#   collapse="true"), its title (the first line in it) is not in that form,
#   it has no text under the title, or it is not closed;
# - the list names a study that does not exist, or one that has its oracle
#   callouts now.
# Examples in fenced code blocks and HTML comments do not count.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob  # for studies/*/index.qmd
list=tools/oracles-pending.txt
# The verdicts of a title (CONTRIBUTING.md, "Oracles"), and its longest length.
VERDICTS="identical|agrees within tolerance|agrees within random variation|differs: documented deviation|differs: seis defect|differs: not explained"
LONGEST=70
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
# an empty problem for a good one. Code blocks (a closing fence has the
# opening's character and at least its length) and HTML comments do not count.
callouts() {
  # The C locale makes every awk count bytes; the em dash is three of them.
  LC_ALL=C awk -v verdicts="$VERDICTS" -v longest="$LONGEST" '
    function run(s, c,   n) { n = 0; while (substr(s, n + 1, 1) == c) n++; return n }
    function add(p) { problem = (problem ? problem "; " : "") p }
    function finish() { print start "\t" problem; state = 0 }
    function titled(t,   i, head, verdict, n, k, v) {
      if (t ~ /^Oracle: none — [^[:space:]]/) return 1
      i = index(t, " — ")
      if (!i) return 0
      head = substr(t, 1, i - 1); verdict = substr(t, i + length(" — "))
      if (head !~ /^Oracle: [^[:space:]]+( [^[:space:]]+)+$/ || head ~ /^Oracle: none( |$)/) return 0
      n = split(verdicts, v, "|")
      for (k = 1; k <= n; k++) if (verdict == v[k]) return 1
      return 0
    }
    {
      t = $0; sub(/^[[:space:]]*/, "", t); c = substr(t, 1, 1)
      n = (c == "`" || c == "~") ? run(t, c) : 0
    }
    code {
      if (c == fc && n >= fl && substr(t, n + 1) ~ /^[[:space:]]*$/) code = 0
      if (state == 2) body = 1
      next
    }
    {  # drop HTML comments, which may span lines
      line = $0; out = ""
      while (line != "") {
        if (comment) {
          i = index(line, "-->"); if (!i) break
          line = substr(line, i + 3); comment = 0
        } else {
          i = index(line, "<!--"); if (!i) { out = out line; break }
          out = out substr(line, 1, i - 1); line = substr(line, i + 4); comment = 1
        }
      }
      line = out
    }
    line == $0 && n >= 3 { code = 1; fc = c; fl = n; if (state == 2) body = 1; next }
    state == 0 && line ~ /^:::+[[:space:]]*[{]/ && line ~ /[{][^}]*[.]oracle([[:space:]}]|$)/ {
      state = 1; start = NR; depth = 1; problem = ""
      if (line !~ /[{][^}]*[.]callout-note([[:space:]}]|$)/) add("it is not a note callout (.callout-note)")
      if (line !~ /[{[:space:]]collapse="true"([[:space:]}]|$)/) add("it is not collapsed (collapse=\"true\")")
      next
    }
    state == 1 && line ~ /^[[:space:]]*$/ { next }
    state == 1 {
      t = substr(line, 4); sub(/[[:space:]]+$/, "", t)
      if (line !~ /^## / || !titled(t))
        add("its title (the first line in it) is not \"## Oracle: <program> <version> — <verdict>\" with a verdict of CONTRIBUTING.md, or \"## Oracle: none — <reason>\"")
      w = t; gsub(/—/, "-", w)
      if (length(w) > longest + 0) add("its title has " length(w) " characters, more than " longest)
      if (line ~ /^:::+[[:space:]]*$/) { finish(); next }
      state = 2; body = 0; next
    }
    state == 2 && line ~ /^:::+[[:space:]]*$/ {
      if (--depth == 0) { if (!body) add("it has no text under its title"); finish() }
      next
    }
    state == 2 {
      if (line ~ /^:::+[[:space:]]*[^[:space:]:]/) depth++
      if (line !~ /^[[:space:]]*$/) body = 1
    }
    END { if (state) { add("it is not closed (:::)"); finish() } }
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
