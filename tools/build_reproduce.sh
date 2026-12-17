#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build studies/<study>/reproduce.zip in the rendered site, for every study,
# from the files committed to git: the scripts, data/SOURCE.md, the
# environment record, REPRODUCE.md (as README.md), tools/environment.py and the
# licences (LICENSE for the code, LICENSE-CONTENT for text and figures).
# Raw data is never in git: this refuses a tracked data/ file other than
# SOURCE.md, any other kind of file in scripts/, and symbolic links.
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
  # Raw data never: data/ may hold only SOURCE.md in git.
  mapfile -t data < <(git ls-files -- "$dir/data")
  [ "${data[*]}" = "$dir/data/SOURCE.md" ] || { echo "$dir/data must track only SOURCE.md: ${data[*]}" >&2; exit 1; }
  mapfile -t files < <(git ls-files -- "$dir/scripts" "$dir/data/SOURCE.md" "$dir/environment.json" "$dir/REPRODUCE.md")
  for f in "${files[@]}"; do
    [ -L "$f" ] && { echo "refusing the symbolic link $f" >&2; exit 1; }
    case $f in
      "$dir/data/SOURCE.md" | "$dir/environment.json" | "$dir/REPRODUCE.md") ;;
      "$dir/scripts/"*.py | "$dir/scripts/"*.sh | "$dir/scripts/requests/"*.txt) ;;  # code and request bodies
      *) echo "refusing $f: not a script, a request body or a study record" >&2; exit 1 ;;
    esac
  done
  for need in "$dir/REPRODUCE.md" "$dir/environment.json" "$dir/data/SOURCE.md" "$dir/scripts/run_all.sh"; do
    printf '%s\n' "${files[@]}" | grep -qxF "$need" || { echo "$need is not committed" >&2; exit 1; }
  done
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
