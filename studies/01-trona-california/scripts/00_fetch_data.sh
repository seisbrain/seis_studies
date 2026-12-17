#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Catalogs, station metadata, faults and the 2019 ruptures that the scripts read,
# by the queries in data/SOURCE.md. The waveforms come later, from
# 02b_download_waveforms.sh. Each download is skipped when its file exists.
# The services return what they hold today: later reviews of the catalogs change
# a few events.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)/data"
UA='generic-research-client/1.0'
mkdir -p "$D/scedc_events" "$D/comcat_detail"
get() {  # get OUT URL: into a temporary file, renamed only on HTTP 200 with a body
  [ -s "$1" ] && return 0
  local part="$1.part.$$" code
  code=$(curl -sS -A "$UA" --max-time 600 -o "$part" -w '%{http_code}' "$2") || code=failed
  if [ "$code" != 200 ] || [ ! -s "$part" ]; then
    rm -f "$part"; echo "$1: download failed (HTTP $code)" >&2; return 1
  fi
  mv "$part" "$1" || return 1
  sleep 0.5
}
CC=https://earthquake.usgs.gov/fdsnws/event/1/query
BOX='minlatitude=35.49&maxlatitude=36.03&minlongitude=-117.72&maxlongitude=-117.04'
PERIOD='starttime=2024-12-16&endtime=2026-12-16'
get "$D/comcat_wide.csv" "$CC?format=csv&$PERIOD&minlatitude=35.3&maxlatitude=36.2&minlongitude=-117.9&maxlongitude=-116.9&orderby=time-asc&limit=20000"
get "$D/comcat.csv" "$CC?format=csv&$PERIOD&$BOX&orderby=time-asc&limit=20000"
for p in focal-mechanism moment-tensor; do
  get "$D/comcat_$p.geojson" "$CC?format=geojson&$PERIOD&$BOX&orderby=time-asc&limit=20000&producttype=$p"
done

# SCSN QuakeML with picks, one request per calendar month (months.txt).
if [ ! -s "$D/scedc_events/months.txt" ]; then
  { echo "2024-12-16 2025-01-01"
    for y in 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
      s="$y-$m-01"; [ "$s" = 2026-12-01 ] && { echo "$s 2026-12-16"; continue; }
      if [ "$m" = 12 ]; then e="$((y + 1))-01-01"; else e="$y-$(printf %02d $((10#$m + 1)))-01"; fi
      echo "$s $e"
    done; done; } > "$D/scedc_events/months.txt"
fi
while read -r s e; do
  get "$D/scedc_events/ev_$s.xml" "https://service.scedc.caltech.edu/fdsnws/event/1/query?starttime=$s&endtime=$e&$BOX&includearrivals=true"
done < "$D/scedc_events/months.txt"

# Detail of every event with an SCSN focal mechanism (fm_ids.txt, from the query above).
[ -s "$D/fm_ids.txt" ] || ${PYTHON:-python} -I -c 'import json, sys; print("\n".join(f["id"] for f in json.load(open(sys.argv[1]))["features"]))' \
  "$D/comcat_focal-mechanism.geojson" > "$D/fm_ids.txt"
while read -r id; do get "$D/comcat_detail/$id.geojson" "$CC?eventid=$id&format=geojson"; done < "$D/fm_ids.txt"

get "$D/stations_1deg.xml" "https://service.scedc.caltech.edu/fdsnws/station/1/query?latitude=35.76&longitude=-117.37&maxradius=1.0&starttime=2024-12-16T00:00:00&endtime=2026-12-16T00:00:00&level=response&channel=HH?,EH?,BH?,HN?,HS?"
get "$D/cgs_qfaults.geojson" "https://gis.conservation.ca.gov/server/rest/services/CGS/FAM_QFaults/MapServer/0/query?where=1%3D1&geometry=-118.0,35.3,-116.8,36.2&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=FLT_NAME,FLT_AGE,LTYPE,SECT_NAME&outSR=4326&f=geojson"
get "$D/rupture_2019_M7.1_us.json" "https://earthquake.usgs.gov/product/shakemap/ci38457511/us/1565900214365/download/rupture.json"
get "$D/rupture_2019_M6.4_us.json" "https://earthquake.usgs.gov/product/shakemap/ci38443183/us/1574877384379/download/rupture.json"
