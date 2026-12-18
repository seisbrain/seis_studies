#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# The seis documentation sets a framed study's theme with seisStudyTheme(dark)
# (theme/embed.html), which calls toggleColorMode, a function internal to
# Quarto's page script: a Quarto upgrade could rename it. Check, in headless
# Chrome on every rendered study page, that window.seisStudyTheme (as the docs
# call it) sets the requested theme, called twice for each: the page is then
# dark, or light, and only that. (Whether it stores the theme cannot be checked
# here: on a file:// page Quarto keeps the theme in memory only.) It also checks
# the AI warning at the top of the page: shown until that first call, as on the
# site, and hidden after it, as the documentation shows its own.
#
#   tools/check_theme_hook.sh [SITE]   # SITE: the rendered site, _site by default
#
# CHROME names the browser (google-chrome by default, as on GitHub's runners;
# Playwright's chrome-headless-shell works too).
set -euo pipefail
site="${1:-_site}"
chrome="${CHROME:-google-chrome}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# A headless Chrome now and then never exits after its first start: give each
# run a minute (where `timeout` exists), then kill it, and a second try.
limit=""
if command -v timeout >/dev/null; then limit="timeout --kill-after=5 60"; fi

# Runs after the page's own load handlers; the result goes on <html>.
probe='<script>window.addEventListener("load", function () { setTimeout(function () {
  var seen = [];
  var warning = document.querySelector(".study-ai-warning");
  function shown() {
    return warning && getComputedStyle(warning).display !== "none" && warning.offsetHeight > 0 ? "shown" : "hidden";
  }
  var before = shown();
  function theme() {
    var body = document.body.classList;
    if (body.contains("quarto-dark") && !body.contains("quarto-light")) return "dark";
    if (body.contains("quarto-light") && !body.contains("quarto-dark")) return "light";
    return "mixed";
  }
  try {
    [true, true, false, false].forEach(function (dark) {
      window.seisStudyTheme(dark);
      seen.push(theme());
    });
  } catch (err) {
    seen.push("error: " + err.message);
  }
  document.documentElement.setAttribute("data-theme-hook", seen.join(" "));
  document.documentElement.setAttribute("data-ai-warning", before + " " + shown());
}, 0); });</script>'
probe="$(printf '%s' "$probe" | tr '\n' ' ')"

status=0
pages=0
for page in "$site"/studies/*/index.html; do
  [ -e "$page" ] || continue
  pages=$((pages + 1))
  dir="$(cd "$(dirname "$page")" && pwd)"
  # The page as rendered, reading its files from its own folder, plus the probe
  awk -v head="<base href=\"file://$dir/\">$probe" '{ print } !done && /<head>/ { print head; done = 1 }' \
    "$page" > "$work/probe.html"
  seen=""
  warned=""
  for try in 1 2; do
    $limit "$chrome" --headless --no-sandbox --disable-gpu --no-first-run \
      --user-data-dir="$work/profile-$pages-$try" --virtual-time-budget=5000 \
      --dump-dom "file://$work/probe.html" > "$work/dom.html" 2>/dev/null || true
    seen="$(sed -n 's/.*data-theme-hook="\([^"]*\)".*/\1/p' "$work/dom.html" | head -n 1)"
    warned="$(sed -n 's/.*data-ai-warning="\([^"]*\)".*/\1/p' "$work/dom.html" | head -n 1)"
    [ -n "$seen" ] && break
  done
  if [ "$seen" != "dark dark light light" ]; then
    echo "$page: seisStudyTheme gave '${seen:-no result}', not 'dark dark light light'; update theme/embed.html for this Quarto" >&2
    status=1
  elif [ "$warned" != "shown hidden" ]; then
    echo "$page: the AI warning was '${warned:-not found}' before and after seisStudyTheme, not 'shown hidden'" >&2
    status=1
  else
    echo "ok: $page"
  fi
done
if [ "$pages" -eq 0 ]; then
  echo "no study pages under $site/studies" >&2
  exit 1
fi
exit "$status"
