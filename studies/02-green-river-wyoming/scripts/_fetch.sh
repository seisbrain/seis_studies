# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Sourced by the download scripts; needs UA set.
# A download lands in <file>.part and is renamed only on HTTP 200 (204, no data,
# leaves <file>.nodata); any other answer or a failed transfer stops the script.
fetch() {  # fetch OUT URL [curl options]
  local out=$1 url=$2; shift 2
  { [ -s "$out" ] || [ -e "$out.nodata" ]; } && return 0
  local code
  code=$(curl -sS -A "$UA" --max-time 900 -o "$out.part" -w '%{http_code}' "$@" "$url") || { rm -f "$out.part"; echo "$out: transfer failed" >&2; return 1; }
  case $code in
    200) mv "$out.part" "$out" ;;
    204) rm -f "$out.part"; : > "$out.nodata" ;;
    *) rm -f "$out.part"; echo "$out: HTTP $code" >&2; return 1 ;;
  esac
  echo "$(basename "$out") $code" >> "${LOG:-/dev/null}"
  sleep 0.5
}
