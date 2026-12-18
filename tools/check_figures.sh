#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Every figure of a study is drawn for both themes: fig/<name>.<ext> for the
# light theme and fig/<name>.dark.<ext> for the dark one (CONTRIBUTING.md,
# "Figures"); the site shows the one for the reader's theme. Fail when
# - a figure has no dark variant and is not listed in
#   tools/light-only-figures.txt (the site puts those on a dimmed light card
#   in the dark theme);
# - a dark variant has no light figure;
# - the list names a file that does not exist, or a figure that has its dark
#   variant now.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob  # for studies/*/fig
list=tools/light-only-figures.txt
status=0
fail() { echo "$*" >&2; status=1; }

# The listed figures: one path per line; "#" starts a comment. (No arrays or
# mapfile: macOS runs this with bash 3.2.)
exceptions() {
  [ -f "$list" ] || return 0
  sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$list"
}
listed() { exceptions | grep -qxF -- "$1"; }

for dir in studies/*/fig; do
  case $dir in studies/_* | studies/.*) continue ;; esac
  # Every image under fig/, in subfolders too, whatever the case of its extension
  while IFS= read -r -d '' figure; do
    name=${figure##*/}
    folder=${figure%/*}
    stem=${name%.*}
    ext=${name##*.}
    case $stem in
      *.dark)
        light="$folder/${stem%.dark}.$ext"
        [ -f "$light" ] || fail "$figure: a dark variant without its figure $light"
        ;;
      *)
        if [ -f "$folder/$stem.dark.$ext" ]; then
          if listed "$figure"; then fail "$figure has its dark variant now: remove it from $list"; fi
        elif ! listed "$figure"; then
          fail "$figure has no dark variant ($stem.dark.$ext): draw one (CONTRIBUTING.md, \"Figures\"), or list the figure in $list with the reason"
        fi
        ;;
    esac
  done < <(find "$dir" -type f \( -iname '*.png' -o -iname '*.svg' -o -iname '*.jpg' -o -iname '*.jpeg' \
             -o -iname '*.webp' -o -iname '*.gif' \) -print0)
done
while IFS= read -r figure; do
  [ -f "$figure" ] || fail "$list names $figure, which does not exist"
done < <(exceptions)
exit $status
