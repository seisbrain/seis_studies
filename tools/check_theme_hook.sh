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
# that the page has one AI warning and when it shows. Each page is checked on its
# own, framed by a page that shows the warning (as the documentation does), and
# framed by one that does not (as older documentation did). The warning shows
# until the first call, and after it too, unless the framing page shows its own.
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

# Runs after the page's own load handlers; the result goes on <html>, and on
# the framing page's <html> when framed.
probe='<script>window.addEventListener("load", function () { setTimeout(function () {
  var seen = [];
  var warnings = document.querySelectorAll(".study-ai-warning");
  function shown() {
    var w = warnings[0];
    return w && getComputedStyle(w).display !== "none" && w.offsetHeight > 0 ? "shown" : "hidden";
  }
  var warned = [warnings.length, shown()];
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
      warned.push(shown());
    });
  } catch (err) {
    seen.push("error: " + err.message);
  }
  var framed = window.self !== window.top;
  var result = { "data-theme-hook": seen.join(" "), "data-ai-warning": warned.join(" "), "data-where": framed ? "framed" : "alone" };
  for (var key in result) {
    document.documentElement.setAttribute(key, result[key]);
    if (framed) window.top.document.documentElement.setAttribute(key, result[key]);
  }
}, 0); });</script>'
probe="$(printf '%s' "$probe" | tr '\n' ' ')"

# Pages of the docs framing the study, with the AI warning above it and without
frame='<iframe src="probe.html" style="width: 1000px; height: 900px"></iframe>'
callout='<div class="callout callout-style-default callout-warning callout-titled"><div class="callout-title-container">Conducted by an AI agent, not reviewed by a human</div><p>This case study was conducted by an AI agent, and its results have not been reviewed by a human.</p></div>'
printf '<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>%s%s</body></html>\n' "$callout" "$frame" > "$work/docs.html"
printf '<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>%s</body></html>\n' "$frame" > "$work/older-docs.html"

status=0
pages=0
for page in "$site"/studies/*/index.html; do
  [ -e "$page" ] || continue
  pages=$((pages + 1))
  dir="$(cd "$(dirname "$page")" && pwd)"
  # The page as rendered, reading its files from its own folder, plus the probe
  awk -v head="<base href=\"file://$dir/\">$probe" '{ print } !done && /<head>/ { print head; done = 1 }' \
    "$page" > "$work/probe.html"
  ok=1
  for where in alone docs older-docs; do
    seen=""
    warned=""
    # Framed, the probe reaches the framing page, and the page's script the
    # framing page's warning: file:// pages need --allow-file-access-from-files
    # to be one origin, as the docs and studies are.
    for try in 1 2; do
      $limit "$chrome" --headless --no-sandbox --disable-gpu --no-first-run --allow-file-access-from-files \
        --user-data-dir="$work/profile-$pages-$where-$try" --virtual-time-budget=5000 \
        --dump-dom "file://$work/$([ "$where" = alone ] && echo probe || echo "$where").html" > "$work/dom.html" 2>/dev/null || true
      seen="$(sed -n 's/.*data-theme-hook="\([^"]*\)".*/\1/p' "$work/dom.html" | head -n 1)"
      warned="$(sed -n 's/.*data-ai-warning="\([^"]*\)".*/\1/p' "$work/dom.html" | head -n 1)"
      got="$(sed -n 's/.*data-where="\([^"]*\)".*/\1/p' "$work/dom.html" | head -n 1)"
      [ -n "$seen" ] && break
    done
    expected="1 shown shown shown shown shown"
    [ "$where" = docs ] && expected="1 shown hidden hidden hidden hidden"
    if [ "$got" != "$([ "$where" = alone ] && echo alone || echo framed)" ]; then
      echo "$page ($where): the probe gave no result" >&2
      ok=0
    elif [ "$seen" != "dark dark light light" ]; then
      echo "$page ($where): seisStudyTheme gave '${seen:-no result}', not 'dark dark light light'; update theme/embed.html for this Quarto" >&2
      ok=0
    elif [ "$warned" != "$expected" ]; then
      echo "$page ($where): the AI warnings (how many, then shown or hidden before and after each seisStudyTheme) were '$warned', not '$expected'" >&2
      ok=0
    fi
  done
  if [ "$ok" = 1 ]; then echo "ok: $page"; else status=1; fi
done
if [ "$pages" -eq 0 ]; then
  echo "no study pages under $site/studies" >&2
  exit 1
fi
exit "$status"
