#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Second, reverse-order worker for 04b (two connections at most); stops at the first event already fetched.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
. "$GR/scripts/_fetch.sh"
NODATA_OK=1  # an event with no waveforms is an answer, not an error
D=$GR/data/waveforms; LOG=$GR/data/waveforms_download.log
for f in $(ls -r $GR/data/waveform_requests/*.txt); do
  id=$(basename $f .txt)
  # stop where 04b has been: a finished event or one it is downloading
  { [ -e $D/$id.mseed ] || [ -e $D/$id.mseed.nodata ] || compgen -G "$D/$id.mseed.part.*" > /dev/null; } && break
  fetch $D/$id.mseed https://service.earthscope.org/fdsnws/dataselect/1/query --data-binary @$f
done
