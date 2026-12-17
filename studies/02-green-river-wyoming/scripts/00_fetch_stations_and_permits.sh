#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Station metadata (EarthScope FDSN) and the WDEQ permit polygons (WSGS) that the
# scripts read; see data/SOURCE.md. Each download is skipped when its file exists.
# The three POST bodies in scripts/requests/ are the station lists the study sent:
# every station with a UUSS pick, the stations of the waveform requests, and every
# BH/HH/EH/SH station of the 1995 and 2000 collapse requests (to 8 degrees).
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
ST=https://service.earthscope.org/fdsnws/station/1/query
D=$GR/data/stations; mkdir -p "$D/picks" "$D/waveforms" "$D/collapses" "$GR/data/wsgs"
get() { [ -s "$1" ] || { curl -sS -f -A "$UA" -o "$1" "$2"; sleep 0.5; }; }
post() { [ -s "$1" ] || { curl -sS -f -A "$UA" --max-time 900 --data-binary @"$2" -o "$1" "$ST"; sleep 0.5; }; }
get "$D/stations_look.txt" "$ST?latitude=41.6&longitude=-109.8&maxradius=3.0&level=station&format=text&starttime=1990-01-01&channel=HH?,BH?,EH?,HN?,EN?,SH?"
post "$D/picks/stations_picks.xml" "$GR/scripts/requests/post_picks.txt"
post "$D/waveforms/stations_waveforms.xml" "$GR/scripts/requests/post_waveforms.txt"
post "$D/collapses/stations_collapses.xml" "$GR/scripts/requests/post_collapses.txt"
get "$GR/data/wsgs/q5.geojson" "https://portal.wsgs.wyo.gov/ags/rest/services/Minerals/Mines/MapServer/5/query?geometry=-110.15,41.35,-109.45,41.85&geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&outFields=*&f=geojson"
ls -la "$D"/*/ "$GR/data/wsgs"
