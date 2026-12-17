#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Send each event's POST body to the EarthScope dataselect service, one at a time.
set -uo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
D=$GR/data/waveforms; mkdir -p $D
LOG=$GR/data/waveforms_download.log
for f in $GR/data/waveform_requests/*.txt; do
  id=$(basename $f .txt)
  [ -s $D/$id.mseed ] && continue
  r=$(curl -sS -A "$UA" --max-time 600 -w '%{http_code} %{size_download} %{time_total}' --data-binary @$f -o $D/$id.mseed https://service.earthscope.org/fdsnws/dataselect/1/query)
  echo "$id $r" >> $LOG
  sleep 0.5
done
du -sh $D; awk '{print $2}' $LOG | sort | uniq -c
