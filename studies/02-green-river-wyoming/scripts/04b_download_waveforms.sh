#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Send each event's POST body to the EarthScope dataselect service, one at a time.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
. "$GR/scripts/_fetch.sh"
NODATA_OK=1  # an event with no waveforms is an answer, not an error
D="$GR/data/waveforms"; mkdir -p "$D"
LOG="$GR/data/waveforms_download.log"
for f in "$GR"/data/waveform_requests/*.txt; do
  id=$(basename "$f" .txt)
  fetch "$D/$id.mseed" https://service.earthscope.org/fdsnws/dataselect/1/query --data-binary "@$f"
done
du -sh "$D"; awk '{print $2}' "$LOG" | sort | uniq -c
