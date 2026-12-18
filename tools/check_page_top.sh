#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Check the top of every rendered page (tools/quarto/page-top.lua): each study
# page opens with the AI warning and its finding, and shows its number in its
# title and in the browser's <title>; the landing page opens with the warning
# for all the studies.
#
#   tools/check_page_top.sh [SITE]   # SITE: the rendered site, _site by default
set -euo pipefail
site="${1:-_site}"
title="Conducted by an AI agent, not reviewed by a human"
title_all="Conducted by AI agents, not reviewed by a human"
study="This case study was conducted by an AI agent, and its results have not been reviewed by a human. Check them before relying on them."
landing="These case studies were conducted by AI agents, and their results have not been reviewed by a human. Check them before relying on them."
status=0
fail() { echo "$1: $2" >&2; status=1; }
# The page as one line, so that a phrase broken over lines still matches
flat() { tr '\n' ' ' < "$1" | tr -s ' '; }
has() { grep -qF -- "$2" <<< "$1"; }

page="$site/index.html"
if [ -e "$page" ]; then
  html="$(flat "$page")"
  has "$html" 'class="study-ai-warning"' && has "$html" "$title_all" && has "$html" "$landing" ||
    fail "$page" "no AI warning for the studies at the top"
else
  fail "$page" "missing"
fi

pages=0
for page in "$site"/studies/*/index.html; do
  [ -e "$page" ] || continue
  slug="$(basename "$(dirname "$page")")"
  case $slug in [0-9]*-*) ;; *) continue ;; esac
  pages=$((pages + 1))
  n="$((10#${slug%%-*}))"
  html="$(flat "$page")"
  has "$html" 'class="study-ai-warning"' && has "$html" "$title" && has "$html" "$study" ||
    fail "$page" "no AI warning at the top"
  has "$html" '<div class="study-finding"> <p><strong>Finding:</strong>' ||
    fail "$page" "no finding under the warning (the front matter's finding:)"
  # The warning comes before the study's text: first in the page's content
  first="$(sed -n 's/.*<main[^>]*>\(.*\)/\1/p' <<< "$html" | sed 's/<header id="title-block-header".*<\/header>//' |
    grep -o '<div class="[^"]*"' | head -n 1)" || true
  [ "$first" = '<div class="study-ai-warning"' ] || fail "$page" "the AI warning is not the first thing under the title"
  grep -qE "<title>$n\. " <<< "$html" || fail "$page" "browser title not numbered $n."
  grep -qE "<h1 class=\"title\">$n\. " <<< "$html" || fail "$page" "page title not numbered $n."
done
[ "$pages" -gt 0 ] || fail "$site/studies" "no study pages"
[ "$status" -eq 0 ] && echo "ok: the AI warning, findings and numbers on $pages study pages and the landing page"
exit "$status"
