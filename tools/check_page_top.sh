#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Check the top of every rendered page (tools/quarto/page-top.lua), against
# studies.json, which lists the studies by slug and unnumbered title:
# - the landing page opens, under its title, with the AI warning for all the
#   studies, and lists every study as "N. Title";
# - every study page opens, under its title, with the AI warning and then its
#   finding, and shows "N. Title" as its title and in the browser's <title>,
#   N from its folder's numeric prefix;
# - every page has one warning, and studies.json's titles carry no number
#   (the seis documentation numbers them from the slug);
# - no two studies share a number, and all numbers are written with the same
#   width (the seis documentation refuses either when it refreshes its pages).
# Needs jq.
#
#   tools/check_page_top.sh [SITE]   # SITE: the rendered site, _site by default
set -euo pipefail
site="${1:-_site}"
title_one="Conducted by an AI agent, not reviewed by a human"
text_one="This case study was conducted by an AI agent, and its results have not been reviewed by a human. Check them before relying on them."
title_all="Conducted by AI agents, not reviewed by a human"
text_all="These case studies were conducted by AI agents, and their results have not been reviewed by a human. Check them before relying on them."
status=0
fail() { echo "$1: $2" >&2; status=1; }

# top PAGE: the page's top as "field<TAB>value" lines: warnings (how many),
# first (what follows the title block: warning or other), warning (its text),
# next (finding if the finding follows the warning directly), finding (its
# text), title, h1, and card (each landing-page link to a study: slug, text).
top() {
  awk '
    function count(s, pat,   n, i) {
      n = 0
      while ((i = index(s, pat)) > 0) { n++; s = substr(s, i + length(pat)) }
      return n
    }
    function text(s) { gsub(/<[^>]*>/, "", s); gsub(/^ +| +$/, "", s); return s }
    { page = page $0 " " }
    END {
      gsub(/[ \t\r]+/, " ", page)
      print "warnings\t" count(page, "class=\"study-ai-warning\"")
      if (match(page, /<title>[^<]*<\/title>/)) print "title\t" substr(page, RSTART + 7, RLENGTH - 15)
      if (match(page, /<h1 class="title">[^<]*<\/h1>/)) print "h1\t" substr(page, RSTART + 18, RLENGTH - 23)
      rest = page
      while (match(rest, /<a href="\.\/studies\/[^"\/]*\/index\.html">[^<]*<\/a>/)) {
        link = substr(rest, RSTART, RLENGTH); rest = substr(rest, RSTART + RLENGTH)
        slug = link; sub(/^<a href="\.\/studies\//, "", slug); sub(/\/.*/, "", slug)
        print "card\t" slug "\t" text(link)
      }
      h = index(page, "id=\"title-block-header\"")
      if (h == 0) exit
      rest = substr(page, h); rest = substr(rest, index(rest, "</header>") + 9); sub(/^ +/, "", rest)
      w = "<div class=\"study-ai-warning\">"
      if (substr(rest, 1, length(w)) != w) { print "first\tother"; exit }
      print "first\twarning"
      print "warning\t" text(substr(rest, 1, index(rest, "</p>") + 3))
      f = index(rest, "<div class=\"study-finding\">")
      if (f == 0) exit
      # Between the two, only the warning: its one paragraph, then closing tags
      head = substr(rest, 1, f - 1); after = head
      while ((i = index(after, "</p>")) > 0) after = substr(after, i + 4)
      if (count(head, "</p>") == 1 && after ~ /^( ?<\/div>)* ?$/) print "next\tfinding"
      finding = substr(rest, f); finding = substr(finding, 1, index(finding, "</p>") + 3)
      print "finding\t" text(finding)
    }' "$1" | sed 's/&amp;/\&/g; s/&lt;/</g; s/&gt;/>/g; s/&quot;/"/g; s/&#39;/'"'"'/g'
}
field() { awk -F '\t' -v k="$2" '$1 == k { sub(/^[^\t]*\t/, ""); print; exit }' <<< "$1"; }
has() { grep -qF -- "$2" <<< "$1"; }

json="$site/studies.json"
[ -s "$json" ] || { echo "$json: missing" >&2; exit 1; }
studies="$(jq -r '.studies[] | [.slug, .title] | @tsv' "$json")"
[ -n "$studies" ] || fail "$json" "lists no studies"

page="$site/index.html"
if [ -e "$page" ]; then
  landing="$(top "$page")"
  [ "$(field "$landing" warnings)" = 1 ] || fail "$page" "not one AI warning"
  [ "$(field "$landing" first)" = warning ] || fail "$page" "does not open with the AI warning"
  w="$(field "$landing" warning)"
  has "$w" "$title_all" && has "$w" "$text_all" || fail "$page" "the AI warning is not the one for all the studies"
else
  fail "$page" "missing"
  landing=""
fi

pages=0
numbers=" "
width=""
while IFS=$'\t' read -r slug title; do
  [ -n "$slug" ] || continue
  pages=$((pages + 1))
  page="$site/studies/$slug/index.html"
  prefix="${slug%%-*}"
  [[ $slug == *-* && $prefix =~ ^[0-9]+$ ]] || { fail "$json" "$slug has no number"; continue; }
  if [[ $title =~ ^[0-9]+\.[[:space:]] ]]; then fail "$json" "the title of $slug is numbered: $title"; fi
  n="$((10#$prefix))"
  case $numbers in *" $n "*) fail "$json" "$slug repeats study number $n" ;; esac
  numbers="$numbers$n "
  [ -n "$width" ] || width="${#prefix}"
  [ "${#prefix}" = "$width" ] || fail "$json" "$slug: number width ${#prefix}, but the first study's is $width"
  [ "$(awk -F '\t' -v s="$slug" '$1 == "card" && $2 == s { sub(/^[^\t]*\t[^\t]*\t/, ""); print }' <<< "$landing")" = "$n. $title" ] ||
    fail "$site/index.html" "no card \"$n. $title\" for $slug"
  [ -e "$page" ] || { fail "$page" "missing"; continue; }
  info="$(top "$page")"
  [ "$(field "$info" warnings)" = 1 ] || fail "$page" "not one AI warning"
  [ "$(field "$info" first)" = warning ] || fail "$page" "does not open with the AI warning"
  w="$(field "$info" warning)"
  has "$w" "$title_one" && has "$w" "$text_one" || fail "$page" "the AI warning is not the one for a study"
  [ "$(field "$info" next)" = finding ] || fail "$page" "the finding does not follow the AI warning"
  case $(field "$info" finding) in "Finding: "?*) ;; *) fail "$page" "no finding (the front matter's finding:)" ;; esac
  [ "$(field "$info" h1)" = "$n. $title" ] || fail "$page" "page title is not \"$n. $title\""
  case $(field "$info" title) in "$n. $title – "*) ;; *) fail "$page" "browser title is not \"$n. $title – …\"" ;; esac
done <<< "$studies"

for page in "$site"/studies/[0-9]*-*/index.html; do
  [ -e "$page" ] || continue
  slug="$(basename "$(dirname "$page")")"
  awk -F '\t' -v s="$slug" '$1 == s { found = 1 } END { exit !found }' <<< "$studies" || fail "$page" "not in studies.json"
done
[ "$status" -eq 0 ] && echo "ok: the AI warning, findings and numbered titles on $pages study pages and the landing page"
exit "$status"
