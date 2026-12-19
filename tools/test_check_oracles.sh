#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# check_oracles.sh passes on the repository and on studies with good oracle
# callouts, and fails on each missing, malformed or stale case.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash "$root/tools/check_oracles.sh"

good='::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical

Body.
:::'
site() {  # site <index.qmd text>: a fresh copy with one study holding this page
  rm -rf "$work/site"
  mkdir -p "$work/site/tools" "$work/site/studies/01-x" "$work/site/studies/_template"
  cp "$root/tools/check_oracles.sh" "$work/site/tools/"
  printf '%s\n' "$1" > "$work/site/studies/01-x/index.qmd"
  : > "$work/site/studies/_template/index.qmd"  # the template is not published
}
check() { bash "$work/site/tools/check_oracles.sh"; }
expect_fail() {
  if check 2>/dev/null; then echo "not refused: $1" >&2; exit 1; fi
}
expect_only() {  # expect_only <message> <case>: refused with this message alone
  if check 2>"$work/err"; then echo "not refused: $2" >&2; exit 1; fi
  if ! grep -qF "$1" "$work/err" || [ "$(wc -l < "$work/err")" -ne 1 ]; then
    echo "refused for another reason: $2" >&2; cat "$work/err" >&2; exit 1
  fi
}
expect_section() { expect_only "the section \"$1\" has no oracle callout" "$2"; }
list() { printf '%s\n' "$@" > "$work/site/tools/oracles-pending.txt"; }
issues() { printf '%s\n' "$@" > "$work/site/tools/issues-pending.txt"; }

site "$good";                                    check
site "# Study

$good

Text.

$good";                                          check  # one per section
site "::: {.callout-note .oracle collapse=\"true\"}

## Oracle: none — no original program does this

Why not.
:::";                                            check  # blank line before the title
site "Text.";                                    expect_fail "no oracle callout"
site "Text."; list "# pending" "studies/01-x  # reason"; check
site "$good"; list studies/01-x;                 expect_fail "listed with its callouts"
site "$good"; list studies/02-y;                 expect_fail "listed but missing"
site '::: {.callout-note .oracle collapse="true"}
## Comparison with HASH
:::';                                            expect_fail "title without Oracle:"
site '::: {.callout-note .oracle}
## Oracle: HASH 1.2 — identical
:::';                                            expect_fail "not collapsed"
site '::: {.callout-note .oracle collapse="true"}
:::';                                            expect_fail "no title"
site '::: {.callout-note .oracle collapse="true"}';  expect_fail "empty at the end"
site '```markdown
::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical
:::
```';                                            expect_fail "only an example in a code block"
site '::: {.callout-note .oracles collapse="true"}
## Oracle: HASH 1.2 — identical
:::';                                            expect_fail "another class"
site '::: {.oracle collapse="true"}
## Oracle: HASH 1.2 — identical

Body.
:::';                                            expect_fail "not a callout"
site '::: {.callout-note .oracle data-collapse="true"}
## Oracle: HASH 1.2 — identical

Body.
:::';                                            expect_fail "data-collapse"
site '::: {.callout-note .oracle collapse="trueish"}
## Oracle: HASH 1.2 — identical

Body.
:::';                                            expect_fail "collapse not exactly true"
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical';                expect_fail "a title, then the end of the file"
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical
:::';                                            expect_fail "no text under the title"
site "<!--
$good
-->";                                            expect_fail "only in an HTML comment"
site "Text. <!-- a note --> More.

<!-- $good -->";                                 expect_fail "only in a one-line HTML comment"
site '~~~~markdown
```
::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical

Body.
:::
```
~~~~';                                           expect_fail "only in a longer tilde fence holding backticks"
site "<!-- a comment -->

$good";                                          check  # a comment elsewhere
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical

::: {.column-margin}
A nested div.
:::

```python
x = 1
```
:::';                                            check  # nested div and code inside
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 — identical

````markdown
```
:::
```
````
:::';                                            check  # a fence of four holding a fence of three
# Every section needs a callout, apart from the unchecked ones.
site "---
title: A study
## a YAML comment, not a section
---

Introduction.

## The question

Why?

## Summary

$good

## 1. Data

The data.

## 2. Results {#sec-results}

### A subsection

$good

## 3. Interpretation

::: {.panel-tabset}
## A tab, not a section

Text.
:::

<!--
## A heading in a comment
-->

\`\`\`markdown
## A heading in a code block
\`\`\`

$good

## Changes since the previous run {#changes}

Changes.

## References

## Bugs and friction found in seis {#bugs}

B1.";                                            check  # every result section has one
site "## Summary

Text.

## 2. Results

$good";                                          expect_section "Summary" "a section without a callout"
site "## Summary

$good

## 2. Results {#sec-results}

Text.";                                          expect_section "2. Results" "the last section without one"
site "## Summary

$good

## 1. Data and its quality

Text.";                                          expect_section "1. Data and its quality" "an unchecked name with more words"
site "## Summary

$good

## 2. Results

::: {.callout-note}
## A note

Text.
:::";                                            expect_section "2. Results" "only another callout in it"
site "## Summary

Text.

## 2. Results

Text."; list studies/01-x;                       check  # pending: sections not checked
titled() {  # titled <title> [body]: a good callout with this title line
  printf '::: {.callout-note .oracle collapse="true"}\n%s\n\n%s\n:::' "$1" "${2-Body.}"
}
for verdict in "identical" "agrees within tolerance" "agrees within random variation" \
  "differs: documented deviation" "differs: seis defect"; do
  site "$(titled "## Oracle: GrowClust 53226cf — $verdict")"; check
done
site "$(titled "## Oracle: none — a defect in the documentation")"; check
# "Not explained" links the issue that tracks it.
unexplained() { titled "## Oracle: HASH 1.2 — differs: not explained" "$1"; }
url=https://github.com/seisbrain
no_issue='without a link to the issue'
site "$(unexplained "Why: [seis#81]($url/seis/issues/81).")";           check
site "$(unexplained "Why: [#20]($url/seis_studies/issues/20).")";        check
site "$(unexplained "Not known.")";                                     expect_only "$no_issue" "no issue"
site "$(unexplained "See [seis#62]($url/seis/pull/62).")";              expect_only "$no_issue" "a pull request"
site "$(unexplained "See [ObsPy](https://github.com/obspy/obspy/issues/1).")"; expect_only "$no_issue" "another repository's issue"
site "$(unexplained "Why: [seis#81]($url/seis/issues/81 is not known.")"; expect_only "$no_issue" "an issue link left open"
site "$(unexplained "Not known. <!-- [seis#81]($url/seis/issues/81) -->")"; expect_only "$no_issue" "an issue in a comment"
site "$(unexplained "Not known.")

Text with [seis#81]($url/seis/issues/81).

$good";                                          expect_only "$no_issue" "an issue outside the callout"
site "$(unexplained "Not known.")"; issues "studies/01-x  # reason";     check
site "$good"; issues studies/01-x;                                       expect_only "links an issue in every" "listed without need"
site "$good"; issues studies/02-y;                                       expect_only "has no index.qmd" "an issue list naming a missing study"
p50=$(printf 'P%.0s' $(seq 40))" "$(printf 'v%.0s' $(seq 9))   # 50 characters
site "$(titled "## Oracle: $p50 — identical")";              check  # 70 characters
site "$(titled "## Oracle: ${p50}v — identical")";           expect_fail "71 characters"
site "$(titled "## Oracle: HASH 1.2 (identical)")";          expect_fail "the old form"
site "$(titled "## Oracle: HASH 1.2 — agrees")";             expect_fail "a verdict not in the list"
site "$(titled "## Oracle: HASH 1.2 — Identical")";          expect_fail "a verdict in another case"
site "$(titled "## Oracle: HASH 1.2 — identical.")";         expect_fail "a verdict with a full stop"
site "$(titled "## Oracle: HASH 1.2 — differs: other")";     expect_fail "another reason to differ"
site "$(titled "## Oracle: HASH 1.2 - identical")";          expect_fail "a hyphen for the dash"
site "$(titled "## Oracle: HASH — identical")";              expect_fail "no version"
site "$(titled "## Oracle: none — ")";                       expect_fail "none without a reason"
site "$(titled "## Oracle: none 1.2 — identical")";          expect_fail "none as a program"
site "$(titled "### Oracle: HASH 1.2 — identical")";         expect_fail "a level-3 title"
echo "check_oracles.sh: all cases behave"
