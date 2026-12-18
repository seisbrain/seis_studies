#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build studies/<study>/reproduce.zip in the rendered site, for every study,
# from the files committed to git: the scripts, data/SOURCE.md, the
# environment record, REPRODUCE.md (as README.md, with the AI warning of the
# study's page under its heading), tools/environment.py and the licences
# (LICENSE for the code, LICENSE-CONTENT for text and figures).
# Raw data is never in git: this refuses a tracked data/ file other than
# SOURCE.md, any other kind of file in scripts/, and symbolic links. Every
# member is copied from git's index (what `git ls-files` lists), not from the
# working tree, so a local edit or a link put in a file's place cannot enter
# the archive.
#
#   tools/build_reproduce.sh [SITE_DIR]     (default _site)
set -euo pipefail
cd "$(dirname "$0")/.."
site=${1:-_site}
[ -d "$site" ] || { echo "no rendered site at $site" >&2; exit 1; }
stage=$(mktemp -d)
warning="> **Conducted by an AI agent, not reviewed by a human.** This case study was conducted by an AI agent, and its results have not been reviewed by a human. Check them before relying on them."
trap 'rm -rf "$stage"' EXIT

copy() {  # copy PATH DEST: the indexed blob of a regular file
  local mode
  mode=$(git ls-files -s -- "$1" | awk '{ print $1 }')
  case $mode in
    100644) ;;
    100755) ;;
    *) echo "refusing $1: not a regular file in git (mode ${mode:-none})" >&2; exit 1 ;;
  esac
  mkdir -p "$(dirname "$2")"
  git cat-file blob ":$1" > "$2"
  [ "$mode" = 100755 ] && chmod +x "$2"
  return 0
}

for dir in studies/*/; do
  dir=${dir%/}
  slug=$(basename "$dir")
  case $slug in _* | .*) continue ;; esac
  # Raw data never: data/ may hold only SOURCE.md in git.
  mapfile -t data < <(git ls-files -- "$dir/data")
  [ "${data[*]}" = "$dir/data/SOURCE.md" ] || { echo "$dir/data must track only SOURCE.md: ${data[*]}" >&2; exit 1; }
  mapfile -t files < <(git ls-files -- "$dir/scripts" "$dir/data/SOURCE.md" "$dir/environment.json" "$dir/REPRODUCE.md")
  for f in "${files[@]}"; do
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
    copy "$f" "$stage/$slug/$rel"
  done
  # The warning at the top of every study page (tools/quarto/page-top.lua)
  awk -v w="$warning" 'NR == 1 { print; print ""; print w; next } { print }' \
    "$stage/$slug/README.md" > "$stage/$slug/README.md.new"
  mv "$stage/$slug/README.md.new" "$stage/$slug/README.md"
  copy tools/environment.py "$stage/$slug/tools/environment.py"
  copy LICENSE "$stage/$slug/LICENSE"
  copy LICENSE-CONTENT "$stage/$slug/LICENSE-CONTENT"
  mkdir -p "$site/studies/$slug"
  out=$(cd "$site/studies/$slug" && pwd)/reproduce.zip
  rm -f "$out"
  (cd "$stage" && zip -q -r -X "$out" "$slug")
  echo "$out: ${#files[@]} files"
done
