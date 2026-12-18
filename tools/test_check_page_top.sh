#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_page_top.sh passes on pages that open with the AI warning and the
# finding under a numbered title, and fails on each missing or misplaced part.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
title="Conducted by an AI agent, not reviewed by a human"
title_all="Conducted by AI agents, not reviewed by a human"
one="This case study was conducted by an AI agent, and its results have not been reviewed by a human. Check them before relying on them."
all="These case studies were conducted by AI agents, and their results have not been reviewed by a human. Check them before relying on them."

warning() {  # warning TEXT [TITLE]: the callout as Quarto renders it
  printf '<div class="study-ai-warning">\n<div class="callout callout-style-default callout-warning callout-titled">\n'
  printf '<div class="callout-title-container flex-fill">\n%s\n</div>\n' "${2:-$title}"
  printf '<div class="callout-body-container callout-body">\n<p>%s</p>\n</div>\n</div>\n</div>\n' "$1"
}
finding='<div class="study-finding">
<p><strong>Finding:</strong> It works.</p>
</div>'
page() {  # page N BODY [H1]: a study page
  local h1="${3:-$1. A study}"
  printf '<html><head><title>%s – seis case studies</title></head><body>\n' "$h1"
  printf '<main class="content" id="quarto-document-content">\n<header id="title-block-header" class="quarto-title-block default">\n'
  printf '<div class="quarto-title"><h1 class="title">%s</h1></div>\n</header>\n%s\n<p>Text.</p>\n</main></body></html>\n' "$h1" "$2"
}
site() {  # site BODY [H1]: a landing page and study 7 with this body
  rm -rf "$work/site"
  mkdir -p "$work/site/studies/07-x" "$work/site/studies/_template"
  { printf '<html><body><main>\n'; warning "$all" "$title_all"; printf '</main></body></html>\n'; } > "$work/site/index.html"
  page 7 "$1" "${2:-}" > "$work/site/studies/07-x/index.html"
}
check() { bash "$root/tools/check_page_top.sh" "$work/site" > /dev/null; }
expect_fail() {
  if check 2>/dev/null; then echo "not refused: $1" >&2; exit 1; fi
}

site "$(warning "$one")
$finding";                                   check
site "$(warning "$one")
$finding" "7. A study";                      check
site "$finding";                             expect_fail "no warning"
site "$(warning "$one")";                    expect_fail "no finding"
site "$(warning "$all")
$finding";                                   expect_fail "the landing page's text on a study"
site "$finding
$(warning "$one")";                          expect_fail "warning below the finding"
site "<div class=\"callout callout-note\"><p>Note.</p></div>
$(warning "$one")
$finding";                                   expect_fail "warning not first"
site "$(warning "$one")
$finding" "A study";                         expect_fail "unnumbered title"
site "$(warning "$one")
$finding" "70. A study";                     expect_fail "wrong number"
site "$(warning "$one")
$finding"; printf '<html><body></body></html>\n' > "$work/site/index.html"; expect_fail "landing page without the warning"
site "$(warning "$one")
$finding"; rm -r "$work/site/studies/07-x";  expect_fail "no study pages"
site "$(warning "$one")
$finding"; { printf '<html><body>\n'; warning "$all"; printf '</body></html>\n'; } > "$work/site/index.html"; expect_fail "landing page with the singular title"
echo "check_page_top.sh: all cases behave"
