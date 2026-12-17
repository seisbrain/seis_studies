# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Sourced by the download scripts; needs UA set.
# A download lands in a temporary file of this process and is renamed only on
# HTTP 200 with a body. HTTP 204 (no data) is accepted only where NODATA_OK=1
# (the waveform requests), and leaves <file>.nodata; any other answer, an empty
# body or a failed transfer stops the script.
fetch() {  # fetch OUT URL [curl options]
  local out=$1 url=$2; shift 2
  { [ -s "$out" ] || [ -e "$out.nodata" ]; } && return 0
  local part="$out.part.$$" code
  code=$(curl -sS -A "$UA" --max-time 900 -o "$part" -w '%{http_code}' "$@" "$url") || code=failed
  if [ "$code" = 204 ] && [ "${NODATA_OK:-0}" = 1 ]; then
    rm -f "$part"; : > "$out.nodata"
  elif [ "$code" = 200 ] && [ -s "$part" ]; then
    mv "$part" "$out"
  else
    rm -f "$part"; echo "$out: download failed (HTTP $code)" >&2; return 1
  fi
  echo "$(basename "$out") $code" >> "${LOG:-/dev/null}"
  sleep 0.5
}
