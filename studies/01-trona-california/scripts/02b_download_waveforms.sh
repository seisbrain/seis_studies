#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Download event waveforms from SCEDC dataselect: one POST per event (72 lines),
# 3 requests at a time. Bodies come from 02_waveform_requests.py (batches of 50 events
# x 24 stations x 3 channels); here they are split per event.
# A download lands in <name>.part and is renamed only on HTTP 200; HTTP 204 (no
# data) leaves <name>.mseed.nodata; any other answer stops the script, so a
# failed transfer is never kept as data. Files already there are skipped.
set -euo pipefail
cd "$(dirname "$0")/../data"
mkdir -p waveforms/events waveform_requests/events
for f in waveform_requests/req_*.txt; do
  b=$(basename "$f" .txt)
  split -l 72 -d -a 3 "$f" "waveform_requests/events/${b}_"
done
fetch() {
  out=waveforms/events/$1.mseed
  { [ -s "$out" ] || [ -e "$out.nodata" ]; } && return 0
  code=$(curl -sS -A "Mozilla/5.0 (generic research client)" --retry 3 --max-time 600 \
    --data-binary @"waveform_requests/events/$1" -o "$out.part" -w "%{http_code}" \
    "https://service.scedc.caltech.edu/fdsnws/dataselect/1/query") || { rm -f "$out.part"; echo "$1: transfer failed" >&2; return 1; }
  case $code in
    200) [ -s "$out.part" ] && mv "$out.part" "$out" || { rm -f "$out.part"; echo "$1: empty or not saved" >&2; return 1; } ;;
    204) rm -f "$out.part"; : > "$out.nodata" || return 1 ;;
    *) rm -f "$out.part"; echo "$1: HTTP $code" >&2; return 1 ;;
  esac
  echo "$1 $code"
}
export -f fetch
ls waveform_requests/events/ | xargs -P 3 -I{} bash -c 'fetch "$1"' _ {}
