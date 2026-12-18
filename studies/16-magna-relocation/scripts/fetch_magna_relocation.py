# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 14 data: the first 48 h of the 2020 Mw 5.7 Magna, Utah, sequence for relocation.

Reference: Pang et al. (2020), GRL 47, e2020GL089798, and their high-resolution catalog
(ISC Seismological Dataset Repository, doi:10.31905/9IE6PAF2). Fetches:
- ISC: magna.zip (magna.txt, README), unpacked.
- USGS ComCat: UUSS events 2020-03-18T13:00 to 2020-03-20T13:10, 40.6-40.9 N,
  112.25-111.9 W, M >= 2.0, each with its UUSS phase-data QuakeML (analyst picks), and the
  mainshock (uu60363602) detail GeoJSON with its moment tensors.
- EarthScope (IRIS) FDSN: StationXML with responses for UU stations within 0.8 degrees of
  40.75 N 112.08 W, and every component of each picked UU instrument (same location and
  band) from 10 s before to 40 s after each origin.
Run: python -I fetch.py OUTDIR
"""
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from obspy import Catalog, Stream, UTCDateTime, read_events
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


ISC = "https://download.isc.ac.uk/datarepository/magna.zip"
blob = get(ISC)
(out / "magna.zip").write_bytes(blob)
zipfile.ZipFile(io.BytesIO(blob)).extractall(out / "pang2020")

COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
q = ("?format=geojson&starttime=2020-03-18T13:00:00&endtime=2020-03-20T13:10:00"
     "&minlatitude=40.6&maxlatitude=40.9&minlongitude=-112.25&maxlongitude=-111.9"
     "&minmagnitude=2.0&orderby=time-asc")
summary = json.loads(get(COMCAT + q))
(out / "comcat_events.geojson").write_bytes(json.dumps(summary).encode())
main = get(COMCAT + "?eventid=uu60363602&format=geojson")
(out / "mainshock_uu60363602.geojson").write_bytes(main)

cat, nopicks, refused = Catalog(), [], []
for feat in summary["features"]:
    try:
        detail = json.loads(get(COMCAT + f"?eventid={feat['id']}&format=geojson"))
    except urllib.error.HTTPError as exc:  # ComCat answers 409 Conflict for one event
        refused.append([feat["id"], exc.code])
        continue
    phase = [p for p in detail["properties"]["products"].get("phase-data", [])
             if p["source"] == "uu"]
    if not phase:
        nopicks.append(feat["id"])
        continue
    xml = get(phase[0]["contents"]["quakeml.xml"]["url"])
    cat += read_events(io.BytesIO(xml), format="QUAKEML")
cat.write(str(out / "events.xml"), format="QUAKEML")

iris = Client("IRIS", timeout=300, user_agent=UA)
t0, t1 = UTCDateTime("2020-03-18T13:00:00"), UTCDateTime("2020-03-20T13:11:00")
inv = iris.get_stations(network="UU", latitude=40.75, longitude=-112.08, maxradius=0.8,
                        starttime=t0, endtime=t1, level="response")
inv.write(str(out / "stations.xml"), format="STATIONXML")
known = {(n.code, s.code) for n in inv for s in n}
st, failed = Stream(), []
for ev in cat:
    o = ev.preferred_origin() or ev.origins[0]
    want = sorted({(p.waveform_id.network_code, p.waveform_id.station_code,
                    p.waveform_id.location_code or "--", p.waveform_id.channel_code[:2] + "?")
                   for p in ev.picks if p.waveform_id.channel_code
                   and (p.waveform_id.network_code, p.waveform_id.station_code) in known})
    if not want:
        continue
    try:
        st += iris.get_waveforms_bulk([(*w, o.time - 10, o.time + 40) for w in want])
    except FDSNNoDataException as exc:  # other errors stop the download
        failed.append([str(ev.resource_id), type(exc).__name__])
st.write(str(out / "waveforms.mseed"), format="MSEED")
log = {"isc": ISC, "comcat_query": COMCAT + q, "comcat_events": len(summary["features"]),
       "events_with_uu_picks": len(cat), "events_without_uu_picks": nopicks, "comcat_refused": refused,
       "picks": sum(len(e.picks) for e in cat), "stations": len(known), "traces": len(st),
       "waveform_failures": failed, "fetched": str(UTCDateTime())}
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
