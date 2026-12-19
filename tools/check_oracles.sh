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
# - a section of it (a "## " heading outside any div, to the next one) has
#   no .oracle callout, unless its heading, without a leading "<n>. " and
#   "{...}", is one of UNCHECKED: the sections that state no result;
# - an .oracle callout is not a collapsed note (.callout-note and exactly
#   collapse="true"), its title (the first line in it) is not in that form,
#   it has no text under the title, or it is not closed;
# - an .oracle callout with the verdict "differs: not explained" has no link
#   to an issue of seisbrain/seis or seisbrain/seis_studies, and its study is
#   not listed in tools/issues-pending.txt;
# - a list names a study that does not exist, or one that does not need it
#   any more.
# Examples in fenced code blocks and HTML comments do not count.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob  # for studies/*/index.qmd
list=tools/oracles-pending.txt
issues=tools/issues-pending.txt
# The verdicts of a title (CONTRIBUTING.md, "Oracles"), and its longest length.
VERDICTS="identical|agrees within tolerance|agrees within random variation|differs: documented deviation|differs: seis defect|differs: not explained"
LONGEST=70
# The sections that state no result of their own: the question, the data,
# what changed since an earlier run of seis, the bugs, the references.
UNCHECKED="The question|Data|Methods|Changes since the previous run|Bugs and friction found in seis|References|Reproduce|Environment"
status=0
fail() { echo "$*" >&2; status=1; }

# pending LIST: the studies in it, one folder per line; "#" starts a comment.
# (No arrays or mapfile: macOS runs this with bash 3.2.)
pending() {
  [ -f "$1" ] || return 0
  sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$1"
}
listed() { pending "$2" | grep -qxF -- "$1"; }  # listed STUDY LIST

# scan FILE: one line per .oracle callout, "callout<TAB><line><TAB><problem>",
# with an empty problem for a good one, one per "not explained" callout that
# links no issue, "issue<TAB><line><TAB>", and one per section without a
# callout, "section<TAB><line><TAB><heading>". Front matter, code blocks (a closing
# fence has the opening's character and at least its length) and HTML
# comments do not count.
scan() {
  # The C locale makes every awk count bytes; the em dash is three of them.
  LC_ALL=C awk -v verdicts="$VERDICTS" -v longest="$LONGEST" -v unchecked="$UNCHECKED" '
    BEGIN { nu = split(unchecked, u, "|") }
    function run(s, c,   n) { n = 0; while (substr(s, n + 1, 1) == c) n++; return n }
    function add(p) { problem = (problem ? problem "; " : "") p }
    function finish() {
      print "callout\t" start "\t" problem
      if (unexplained && !linked) print "issue\t" start "\t"
      state = 0
    }
    function section(h,   bare, k) {
      done_section()
      h = substr(h, 4); sub(/[[:space:]]*[{][^}]*[}][[:space:]]*$/, "", h); sub(/[[:space:]]+$/, "", h)
      bare = h; sub(/^[0-9]+[.][[:space:]]+/, "", bare)
      sline = NR; sname = h; sfree = 0; shas = 0
      for (k = 1; k <= nu; k++) if (bare == u[k]) sfree = 1
    }
    function done_section() {
      if (sline && !shas && !sfree) print "section\t" sline "\t" sname
      sline = 0
    }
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
    NR == 1 && $0 == "---" { front = 1; next }
    front { if ($0 == "---" || $0 == "...") front = 0; next }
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
      # Sections: a "## " heading outside every div starts one.
      if (line ~ /^:::+[[:space:]]*$/) { if (div) div-- }
      else if (line ~ /^:::+[[:space:]]*[^[:space:]:]/) div++
      else if (!div && line ~ /^## /) section(line)
    }
    line == $0 && n >= 3 { code = 1; fc = c; fl = n; if (state == 2) body = 1; next }
    state == 0 && line ~ /^:::+[[:space:]]*[{]/ && line ~ /[{][^}]*[.]oracle([[:space:]}]|$)/ {
      state = 1; start = NR; depth = 1; problem = ""; shas = 1; unexplained = linked = 0
      if (line !~ /[{][^}]*[.]callout-note([[:space:]}]|$)/) add("it is not a note callout (.callout-note)")
      if (line !~ /[{[:space:]]collapse="true"([[:space:]}]|$)/) add("it is not collapsed (collapse=\"true\")")
      next
    }
    state == 1 && line ~ /^[[:space:]]*$/ { next }
    state == 1 {
      t = substr(line, 4); sub(/[[:space:]]+$/, "", t)
      if (line !~ /^## / || !titled(t))
        add("its title (the first line in it) is not \"## Oracle: <program> <version> — <verdict>\" with a verdict of CONTRIBUTING.md, or \"## Oracle: none — <reason>\"")
      unexplained = t ~ / — differs: not explained$/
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
      if (line ~ /\]\(https:\/\/github[.]com\/seisbrain\/(seis|seis_studies)\/issues\/[0-9]+(#[^)]*)?\)/) linked = 1
    }
    END { if (state) { add("it is not closed (:::)"); finish() }; done_section() }
  ' "$1"
}

for page in studies/*/index.qmd; do
  study=${page%/index.qmd}
  case ${study#studies/} in _* | .*) continue ;; esac
  found=$(scan "$page")
  if ! printf '%s\n' "$found" | grep -q '^callout'; then
    listed "$study" "$list" || fail "$page has no oracle callout: compare its results with the original programs (CONTRIBUTING.md, \"Oracles\"), or list $study in $list with the reason"
    continue
  fi
  if listed "$study" "$list"; then fail "$study has its oracle callouts now: remove it from $list"; fi
  if listed "$study" "$issues" && ! printf '%s\n' "$found" | grep -q '^issue'; then
    fail "$study links an issue in every \"not explained\" callout now: remove it from $issues"
  fi
  while IFS="$(printf '\t')" read -r kind line text; do
    case $kind in
      callout) [ -z "$text" ] || fail "$page:$line: an oracle callout where $text" ;;
      issue) listed "$study" "$issues" || fail "$page:$line: an oracle callout with the verdict \"differs: not explained\" without a link to the issue of seisbrain/seis or seisbrain/seis_studies that tracks it (CONTRIBUTING.md, \"Oracles\")" ;;
      section) fail "$page:$line: the section \"$text\" has no oracle callout: add one (\"## Oracle: none — <reason>\" where no original program can check it), or add the heading to UNCHECKED in tools/check_oracles.sh if the section states no result" ;;
    esac
  done <<EOF
$found
EOF
done
for file in "$list" "$issues"; do
  while IFS= read -r study; do
    [ -f "$study/index.qmd" ] || fail "$file names $study, which has no index.qmd"
  done < <(pending "$file")
done
exit $status
