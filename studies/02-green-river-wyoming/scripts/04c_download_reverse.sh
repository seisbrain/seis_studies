#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Second, reverse-order worker for 04b (two connections at most); stops at the first event already fetched.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
. "$GR/scripts/_fetch.sh"
D=$GR/data/waveforms; LOG=$GR/data/waveforms_download.log
for f in $(ls -r $GR/data/waveform_requests/*.txt); do
  id=$(basename $f .txt)
  { [ -e $D/$id.mseed ] || [ -e $D/$id.mseed.nodata ] || [ -e $D/$id.mseed.part ]; } && break
  fetch $D/$id.mseed https://service.earthscope.org/fdsnws/dataselect/1/query --data-binary @$f
done
