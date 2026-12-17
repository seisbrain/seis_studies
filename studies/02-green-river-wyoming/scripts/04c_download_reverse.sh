#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Second, reverse-order worker for 04b (two connections at most); stops at the first event already fetched.
set -uo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
D=$GR/data/waveforms; LOG=$GR/data/waveforms_download.log
for f in $(ls -r $GR/data/waveform_requests/*.txt); do
  id=$(basename $f .txt)
  [ -e $D/$id.mseed ] && break
  r=$(curl -sS -A "$UA" --max-time 600 -w '%{http_code} %{size_download} %{time_total}' --data-binary @$f -o $D/$id.mseed https://service.earthscope.org/fdsnws/dataselect/1/query)
  echo "$id $r" >> $LOG
  sleep 0.5
done
