#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_page_top.sh passes on pages that open with the AI warning and the
# finding under a numbered title, and fails on each missing, misplaced or
# misnumbered part.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
one=("Conducted by an AI agent, not reviewed by a human"
  "This case study was conducted by an AI agent, and its results have not been reviewed by a human. Check them before relying on them.")
all=("Conducted by AI agents, not reviewed by a human"
  "These case studies were conducted by AI agents, and their results have not been reviewed by a human. Check them before relying on them.")

warning() {  # warning TITLE TEXT: the callout as Quarto renders it
  printf '<div class="study-ai-warning">\n<div class="callout callout-style-default callout-warning callout-titled">\n'
  printf '<div class="callout-header d-flex align-content-center">\n<div class="callout-title-container flex-fill">\n'
  printf '<span class="screen-reader-only">Warning</span>%s\n</div>\n</div>\n' "$1"
  printf '<div class="callout-body-container callout-body">\n<p>%s</p>\n</div>\n</div>\n</div>\n' "$2"
}
finding() { printf '<div class="study-finding">\n<p><strong>Finding:</strong>%s</p>\n</div>\n' "${1- It works &amp; is fast.}"; }
page() {  # page TITLE BODY [BROWSER-TITLE]: a page with this title and body
  printf '<html><head><title>%s</title></head><body>\n' "${3:-$1 – seis Case Studies}"
  printf '<header id="quarto-header"><nav>Case Studies</nav></header>\n'
  printf '<main class="content" id="quarto-document-content">\n<header id="title-block-header" class="quarto-title-block default">\n'
  printf '<div class="quarto-title">\n<h1 class="title">%s</h1>\n</div>\n</header>\n%s\n<p>Text.</p>\n</main></body></html>\n' "$1" "$2"
}
card() { printf '<section class="study-card"><h3><a href="./studies/%s/index.html">%s</a></h3></section>\n' "$1" "$2"; }
# site [STUDY-BODY [H1 [BROWSER-TITLE]]]: a landing page and study 7, "Here: this &amp; that";
# an empty argument keeps the default
site() {
  rm -rf "$work/site"
  mkdir -p "$work/site/studies/07-here"
  printf '{"studies": [{"slug": "07-here", "title": "Here: this & that"}]}\n' > "$work/site/studies.json"
  landing "$(warning "${all[@]}")"
  page "${2:-7. Here: this &amp; that}" "${1:-$(warning "${one[@]}")
$(finding)}" "${3:-}" > "$work/site/studies/07-here/index.html"
}
landing() { page "Case Studies" "$1
$(card 07-here "${2:-7. Here: this &amp; that}")" > "$work/site/index.html"; }
check() { bash "$root/tools/check_page_top.sh" "$work/site" > /dev/null; }
expect_fail() {
  if check 2>/dev/null; then echo "not refused: $1" >&2; exit 1; fi
}

site;                                               check
site "$(finding)";                                  expect_fail "no warning"
site "$(warning "${one[@]}")";                      expect_fail "no finding"
site "$(warning "${one[@]}")
$(finding "")";                                     expect_fail "empty finding"
site "$(warning "${all[@]}")
$(finding)";                                        expect_fail "the landing page's warning on a study"
site "$(finding)
$(warning "${one[@]}")";                            expect_fail "warning below the finding"
site "<p>A paragraph first.</p>
$(warning "${one[@]}")
$(finding)";                                        expect_fail "a paragraph before the warning"
site "<div class=\"callout callout-note\"><p>Note.</p></div>
$(warning "${one[@]}")
$(finding)";                                        expect_fail "a note before the warning"
site "$(warning "${one[@]}")
<h2>Heading</h2>
$(finding)";                                        expect_fail "a heading between the warning and the finding"
site "$(warning "${one[@]}")
<p>Text.</p>
$(finding)";                                        expect_fail "a paragraph between the warning and the finding"
site "$(warning "${one[@]}")
$(finding)
$(warning "${one[@]}")";                            expect_fail "two warnings"
site "" "Here: this &amp; that";                    expect_fail "unnumbered title"
site "" "70. Here: this &amp; that";                expect_fail "wrong number"
site "" "" "Here: this &amp; that – seis Case Studies"; expect_fail "unnumbered browser title"
site; landing "";                                   expect_fail "landing page without the warning"
site; landing "$(warning "${one[@]}")";             expect_fail "landing page with a study's warning"
site; landing "<p>Intro.</p>
$(warning "${all[@]}")";                            expect_fail "landing warning not first"
site; landing "$(warning "${all[@]}")" "Here: this &amp; that"; expect_fail "unnumbered card"
site; page "Case Studies" "$(warning "${all[@]}")" > "$work/site/index.html"; expect_fail "no card"
site; printf '{"studies": [{"slug": "07-here", "title": "7. Here: this & that"}]}\n' > "$work/site/studies.json"; expect_fail "numbered title in studies.json"
site; rm -r "$work/site/studies/07-here";           expect_fail "study page missing"
site; mkdir -p "$work/site/studies/08-there"; cp "$work/site/studies/07-here/index.html" "$work/site/studies/08-there/"; expect_fail "page not in studies.json"
site; printf '{"studies": []}\n' > "$work/site/studies.json"; expect_fail "no studies"
two() {  # two SLUG N: study 07-here and a copy of it as SLUG, number N, both listed and on cards
  mkdir -p "$work/site/studies/$1"
  sed "s/7\. Here/$2. Here/" "$work/site/studies/07-here/index.html" > "$work/site/studies/$1/index.html"
  printf '{"studies": [{"slug": "07-here", "title": "Here: this & that"}, {"slug": "%s", "title": "Here: this & that"}]}\n' "$1" > "$work/site/studies.json"
  landing "$(warning "${all[@]}")
$(card "$1" "$2. Here: this &amp; that")"
}
site; two 08-there 8;                               check
site; two 07-again 7;                               expect_fail "repeated number"
site; two 008-there 8;                              expect_fail "number of another width"
site; two 8-there 8;                                expect_fail "number of another width"
site; two x-there 8;                                expect_fail "no number"
site; rm "$work/site/studies.json";                 expect_fail "no studies.json"
echo "check_page_top.sh: all cases behave"
