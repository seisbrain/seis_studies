#!/bin/sh
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Download event waveforms from SCEDC dataselect: one POST per event (72 lines),
# 3 requests at a time. Bodies come from 02_waveform_requests.py (batches of 50 events
# x 24 stations x 3 channels); here they are split per event.
cd "$(dirname "$0")/../data" || exit 1
mkdir -p waveforms/events waveform_requests/events
for f in waveform_requests/req_*.txt; do
  b=$(basename "$f" .txt)
  split -l 72 -d -a 3 "$f" "waveform_requests/events/${b}_"
done
ls waveform_requests/events/ | xargs -P 3 -I{} sh -c '
  out=waveforms/events/{}.mseed
  [ -s "$out" ] && exit 0
  curl -sS -A "Mozilla/5.0 (generic research client)" --retry 3 --data-binary @waveform_requests/events/{} \
    -o "$out" -w "{} %{http_code} %{size_download} %{time_total}\n" \
    "https://service.scedc.caltech.edu/fdsnws/dataselect/1/query"'
