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
## Oracle: HASH 1.2 (identical, 24 of 24 mechanisms)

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
list() { printf '%s\n' "$@" > "$work/site/tools/oracles-pending.txt"; }

site "$good";                                    check
site "# Study

$good

Text.

$good";                                          check  # one per section
site "::: {.callout-note .oracle collapse=\"true\"}

## Oracle: none (no original program does this)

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
## Oracle: HASH 1.2 (identical)
:::';                                            expect_fail "not collapsed"
site '::: {.callout-note .oracle collapse="true"}
:::';                                            expect_fail "no title"
site '::: {.callout-note .oracle collapse="true"}';  expect_fail "empty at the end"
site '```markdown
::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)
:::
```';                                            expect_fail "only an example in a code block"
site '::: {.callout-note .oracles collapse="true"}
## Oracle: HASH 1.2 (identical)
:::';                                            expect_fail "another class"
site '::: {.oracle collapse="true"}
## Oracle: HASH 1.2 (identical)

Body.
:::';                                            expect_fail "not a callout"
site '::: {.callout-note .oracle data-collapse="true"}
## Oracle: HASH 1.2 (identical)

Body.
:::';                                            expect_fail "data-collapse"
site '::: {.callout-note .oracle collapse="trueish"}
## Oracle: HASH 1.2 (identical)

Body.
:::';                                            expect_fail "collapse not exactly true"
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)';                expect_fail "a title, then the end of the file"
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)
:::';                                            expect_fail "no text under the title"
site "<!--
$good
-->";                                            expect_fail "only in an HTML comment"
site "Text. <!-- a note --> More.

<!-- $good -->";                                 expect_fail "only in a one-line HTML comment"
site '~~~~markdown
```
::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)

Body.
:::
```
~~~~';                                           expect_fail "only in a longer tilde fence holding backticks"
site "<!-- a comment -->

$good";                                          check  # a comment elsewhere
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)

::: {.column-margin}
A nested div.
:::

```python
x = 1
```
:::';                                            check  # nested div and code inside
site '::: {.callout-note .oracle collapse="true"}
## Oracle: HASH 1.2 (identical)

````markdown
```
:::
```
````
:::';                                            check  # a fence of four holding a fence of three
echo "check_oracles.sh: all cases behave"
