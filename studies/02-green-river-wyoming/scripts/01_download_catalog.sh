#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# ComCat catalog for the Green River trona district, full history, plus per-event detail GeoJSON.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
. "$GR/scripts/_fetch.sh"
D="$GR/data/comcat"; mkdir -p "$D/detail"
BOX='minlatitude=41.35&maxlatitude=41.85&minlongitude=-110.10&maxlongitude=-109.50'
fetch "$D/comcat.csv" "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1970-01-01&endtime=2026-12-17&$BOX&orderby=time-asc"
# A wider box for context (all types)
mkdir -p "$GR/data/comcat_look"
fetch "$GR/data/comcat_look/wide.csv" "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1970-01-01&endtime=2026-12-17&minlatitude=41.0&maxlatitude=42.2&minlongitude=-110.6&maxlongitude=-109.0&orderby=time-asc"
tail -n +2 "$D/comcat.csv" | python3 -I -c "import csv,sys; [print(r[11]) for r in csv.reader(sys.stdin)]" > "$D/ids.txt"
while read id; do
  fetch "$D/detail/$id.geojson" "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=$id&format=geojson"
done < "$D/ids.txt"
echo "events: $(wc -l < "$D/ids.txt")"
