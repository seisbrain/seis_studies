#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# ComCat catalog for the Green River trona district, full history, plus per-event detail GeoJSON.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
D=$GR/data/comcat; mkdir -p $D/detail
BOX='minlatitude=41.35&maxlatitude=41.85&minlongitude=-110.10&maxlongitude=-109.50'
curl -sS -A "$UA" -o $D/comcat.csv "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1970-01-01&endtime=2026-12-17&$BOX&orderby=time-asc"
# Look-around ring for context (same as data/comcat_look/wide.csv, kept there)
tail -n +2 $D/comcat.csv | python3 -I -c "import csv,sys; [print(r[11]) for r in csv.reader(sys.stdin)]" > $D/ids.txt
while read id; do
  [ -s $D/detail/$id.geojson ] || { curl -sS -A "$UA" -o $D/detail/$id.geojson "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=$id&format=geojson"; sleep 0.3; }
done < $D/ids.txt
echo "events: $(wc -l < $D/ids.txt)"
