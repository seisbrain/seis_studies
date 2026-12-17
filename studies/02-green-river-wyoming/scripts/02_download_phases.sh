#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# UUSS phase-data QuakeML (picks, arrivals, amplitudes) for every ComCat event in the box.
set -euo pipefail
GR="$(cd "$(dirname "$0")/.." && pwd)"
UA='generic-research-client/1.0'
D=$GR/data/comcat; mkdir -p $D/phase_uu
python3 -I -c "
import json,glob,sys
for f in sorted(glob.glob(sys.argv[1]+'/detail/*.geojson')):
    d=json.load(open(f))
    for pr in d['properties']['products'].get('phase-data',[]):
        if pr['source']=='uu':
            print(d['id'], pr['contents']['quakeml.xml']['url'])
" $D > $D/phase_uu_urls.txt
while read id url; do
  [ -s $D/phase_uu/$id.xml ] || { curl -sS -A "$UA" -o $D/phase_uu/$id.xml "$url"; sleep 0.3; }
done < $D/phase_uu_urls.txt
echo "files: $(ls $D/phase_uu | wc -l)"; du -sh $D/phase_uu
