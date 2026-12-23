#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_programs.sh passes on listed names in the list's order, shown as tags,
# and fails on an unknown, repeated or misplaced name and on a missing or
# wrong tag.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/tools/quarto" "$work/studies/07-here" "$work/site/studies/07-here"
cd "$work"
printf '[{"name": "Pick · One", "guide": "user-guide/one.html"},\n {"name": "Locate · Two", "guide": "user-guide/two.html"}]\n' > tools/quarto/programs.json

page() { printf -- '---\ntitle: "Here"\n%s\n---\n\nprograms: text\n' "$1" > studies/07-here/index.qmd; }
tag() { printf '<a href="https://seisbrain.github.io/seis/user-guide/%s.html" class="study-program">%s</a>\n' "$1" "$2"; }
both() { tag one "Pick · One"; tag two "Locate · Two"; }
site() {  # site [PAGE-TAGS [CARD-TAGS [JSON]]]
  page 'programs: ["Pick · One", "Locate · Two"]'
  printf '<p>Finding.</p>\n<div class="study-programs">\n%s\n</div>\n' "${1-$(both)}" > site/studies/07-here/index.html
  printf '<h3><a href="./studies/07-here/index.html">7. Here</a></h3>\n%s\n<h3><a href="./studies/08-there/index.html">8. There</a></h3>\n%s\n' \
    "${2-$(both)}" "$(tag one "Pick · One")" > site/index.html
  printf '{"studies": [{"slug": "07-here", "programs": %s}]}\n' "${3-["Pick · One", "Locate · Two"]}" > site/studies.json
}
check() { bash "$root/tools/check_programs.sh" "$@" > /dev/null; }
expect_fail() {
  local what="$1"; shift
  if check "$@" 2>/dev/null; then echo "not refused: $what" >&2; exit 1; fi
}

page 'programs: ["Pick · One", "Locate · Two"]'; check
page 'programs: ["Locate · Two"]';               check
page 'programs: ["One"]';                        expect_fail "a name that is not in the list"
page 'programs: ["Pick · One", "Pick · One"]';   expect_fail "a name given twice"
page 'programs: ["Locate · Two", "Pick · One"]'; expect_fail "names out of order"
page 'programs: []';                             expect_fail "no names"
page 'programs: [Pick · One]';                   expect_fail "names without quotes"
page 'region: "Here"';                           expect_fail "no programs line"
json='["Pick · One", "Locate · Two"]'
site "$(both)" "$(both)" "$json";                check site
site "$(tag one "Pick · One")" "$(both)" "$json"; expect_fail "a tag missing on the page" site
site "$(both)" "$(tag one "Pick · One")" "$json"; expect_fail "a tag missing on the card" site
site "$(both)" "$(both)" '["Pick · One"]';       expect_fail "a name missing in studies.json" site
site "$(tag one "Pick · One"; tag one "Locate · Two")" "$(both)" "$json"; expect_fail "a link to another guide" site
site "$(both)" "$(both)" "$json"
page 'programs: ["Pick · One", "Locate · Two"]
synthetic: true';                                expect_fail "no tag Synthetic on a study with made-up data" site
sed 's|user-guide/two.html||' tools/quarto/programs.json > list && mv list tools/quarto/programs.json
page 'programs: ["Pick · One"]';                 expect_fail "a program without a guide in the list"
echo "check_programs.sh: all cases behave"
