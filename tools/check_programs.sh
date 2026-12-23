#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Check the seis programs each study is tagged with, against the one list of
# them, tools/quarto/programs.json (the cards of the seis front page):
# - without SITE: every study's front matter has one line `programs: ["...", ...]`
#   with at least one name, each in the list, none twice, in the list's order;
# - with SITE, also: studies.json has the names of the front matter, and the
#   study's page and its card on the landing page show them as tags, each
#   linking to its guide; "Synthetic" is on the pages with synthetic: true only.
# Needs jq.
#
#   tools/check_programs.sh [SITE]   # SITE: the rendered site; run from the root
set -euo pipefail
site="${1:-}"
list=tools/quarto/programs.json
guides="https://seisbrain.github.io/seis/"
status=0
fail() { echo "$1: $2" >&2; status=1; }

jq -e 'length > 0 and (map(.name) | length == (unique | length)) and all((.name, .guide) | type == "string" and length > 0)' "$list" > /dev/null ||
  { echo "$list: not a list of different names with their guides" >&2; exit 1; }

# tags SLUG FILE: "name<TAB>link" of each tag in FILE, on the card of SLUG or,
# with an empty SLUG, on the whole page
tags() {
  awk -v slug="$1" '
    { page = page $0 " " }
    END {
      gsub(/[ \t\r]+/, " ", page)
      if (slug != "") {
        i = index(page, "<a href=\"./studies/" slug "/index.html\">")
        if (i == 0) exit
        page = substr(page, i + 1)
        if ((i = index(page, "<a href=\"./studies/")) > 0) page = substr(page, 1, i)
      }
      while (match(page, /<a href="[^"]*" class="study-program[^"]*">[^<]*<\/a>/)) {
        tag = substr(page, RSTART, RLENGTH); page = substr(page, RSTART + RLENGTH)
        link = tag; sub(/^<a href="/, "", link); sub(/".*/, "", link)
        gsub(/<[^>]*>/, "", tag)
        print tag "\t" link
      }
    }' "$2" | sed 's/&#39;/'"'"'/g; s/&amp;/\&/g; s/’/'"'"'/g'
}

n=0
for page in studies/*/index.qmd; do
  slug="$(basename "$(dirname "$page")")"
  n=$((n + 1))
  names="$(awk '/^---[ \t]*$/ { if (++fence == 2) exit; next } fence == 1 && /^programs:/ { sub(/^programs:[ \t]*/, ""); print }' "$page")"
  if ! jq -es 'length == 1 and (.[0] | type == "array" and length > 0 and all(type == "string"))' <<< "$names" > /dev/null 2>&1; then
    fail "$page" 'no line programs: ["kind · program", ...]'
    continue
  fi
  problem="$(jq -r --slurpfile list "$list" '
    ($list[0] | map(.name)) as $known | . as $names
    | [ (. - $known)[] | "\"\(.)\" is not in the list of programs" ]
    + (if (unique | length) < length then ["a program is named twice"] else [] end)
    + (if all(. as $p | $known | index($p)) and [.[] | . as $p | $known | index($p)] != ([.[] | . as $p | $known | index($p)] | sort)
       then ["the programs are not in the order of the list"] else [] end)
    | join("; ")' <<< "$names")"
  if [ -n "$problem" ]; then
    fail "$page" "$problem ($list)"
    continue
  fi
  [ -n "$site" ] || continue
  case $slug in _*) continue ;; esac
  [ "$(jq -c --arg s "$slug" '.studies[] | select(.slug == $s) | .programs' "$site/studies.json")" = "$(jq -c . <<< "$names")" ] ||
    fail "$site/studies.json" "the programs of $slug are not those of its front matter"
  want="$(jq -r --slurpfile list "$list" --arg guides "$guides" '
    .[] as $p | $list[0][] | select(.name == $p) | "\(.name)\t\($guides)\(.guide)"' <<< "$names")"
  [ "$(tags "" "$site/studies/$slug/index.html")" = "$want" ] || fail "$site/studies/$slug/index.html" "the tags are not the study's programs"
  made_up="$(awk '/^---[ \t]*$/ { if (++fence == 2) exit; next } fence == 1 && /^synthetic:[ \t]*true[ \t]*$/ { print "true" }' "$page")"
  [ "$(jq -r --arg s "$slug" '.studies[] | select(.slug == $s) | .synthetic // empty' "$site/studies.json")" = "$made_up" ] ||
    fail "$site/studies.json" "synthetic of $slug is not that of its front matter"
  shown="$(grep -q 'class="study-synthetic"' "$site/studies/$slug/index.html" && echo true || true)"
  [ "$shown" = "$made_up" ] || fail "$site/studies/$slug/index.html" 'the tag "Synthetic" does not fit the front matter'
  [ "$(tags "$slug" "$site/index.html")" = "$want" ] || fail "$site/index.html" "the tags on the card of $slug are not its programs"
done
[ "$status" -eq 0 ] && echo "ok: the programs of $n pages${site:+, and their tags}"
exit "$status"
