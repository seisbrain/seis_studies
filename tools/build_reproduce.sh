#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build studies/<study>/reproduce.zip in the rendered site, for every study,
# from the files committed to git: the scripts, data/SOURCE.md, the
# environment record, REPRODUCE.md (as README.md), tools/environment.py and the
# licences (LICENSE for the code, LICENSE-CONTENT for text and figures).
# Raw data is never in git, and this refuses any data/ file but SOURCE.md.
#
#   tools/build_reproduce.sh [SITE_DIR]     (default _site)
set -euo pipefail
cd "$(dirname "$0")/.."
site=${1:-_site}
[ -d "$site" ] || { echo "no rendered site at $site" >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

for dir in studies/*/; do
  dir=${dir%/}
  slug=$(basename "$dir")
  case $slug in _* | .*) continue ;; esac
  mapfile -t files < <(git ls-files -- "$dir/scripts" "$dir/data/SOURCE.md" "$dir/environment.json" "$dir/REPRODUCE.md")
  for f in "${files[@]}"; do
    case $f in
      "$dir/data/SOURCE.md" | "$dir/scripts/"* | "$dir/environment.json" | "$dir/REPRODUCE.md") ;;
      *) echo "refusing $f" >&2; exit 1 ;;
    esac
  done
  [ -f "$dir/REPRODUCE.md" ] || { echo "$dir has no REPRODUCE.md" >&2; exit 1; }
  [ "${#files[@]}" -gt 0 ] || { echo "$dir has no committed files" >&2; exit 1; }
  rm -rf "${stage:?}/$slug"
  mkdir -p "$stage/$slug/tools"
  for f in "${files[@]}"; do
    rel=${f#"$dir/"}
    [ "$rel" = REPRODUCE.md ] && rel=README.md
    mkdir -p "$stage/$slug/$(dirname "$rel")"
    cp "$f" "$stage/$slug/$rel"
  done
  cp tools/environment.py "$stage/$slug/tools/"
  cp LICENSE LICENSE-CONTENT "$stage/$slug/"
  mkdir -p "$site/studies/$slug"
  out=$(cd "$site/studies/$slug" && pwd)/reproduce.zip
  rm -f "$out"
  (cd "$stage" && zip -q -r -X "$out" "$slug")
  echo "$out: ${#files[@]} files"
done
