# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 17 data: the first hours of the 2014 Mw 5.1 La Habra sequence, raw to catalog.

References: the SCSN catalog and its published products: the Hauksson, Yang & Shearer (2012)
relocated catalog (current SCEDC release) and the Yang, Hauksson & Shearer (2012) HASH
mechanisms (2014 file). Fetches:
- SCEDC FDSN: SCSN events 2014-03-29T03:00 to 07:00 in 33.82-34.02 N, 118.04-117.84 W, each
  with the network's picks; continuous HH? waveforms for the same 4 h at the 16 broadband stations
  with the most P picks in those events; StationXML with responses.
- SCEDC FTP: the 2014 HASH mechanism file; the relocated catalog cut to the box and to
  2014-03-28 to 2014-04-01 (streamed; only matching lines kept), with its notes PDF.
- USGS ComCat: the mainshock (ci15481673) detail GeoJSON with its moment tensor.
Run: python -I fetch.py OUTDIR
"""
import collections
import json
import sys
import time
import urllib.request
from pathlib import Path

from obspy import Catalog, Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
T0, T1 = UTCDateTime("2014-03-29T03:00:00"), UTCDateTime("2014-03-29T07:00:00")
BOX = dict(minlatitude=33.82, maxlatitude=34.02, minlongitude=-118.04, maxlongitude=-117.84)
FTP = "https://scedc.caltech.edu/ftp/catalogs/hauksson/"


def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=600)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


client = Client("SCEDC", timeout=600, user_agent=UA)
summary = client.get_events(starttime=T0, endtime=T1, **BOX)
cat = Catalog()
for ev in summary:
    evid = str(ev.resource_id).split("eventid=")[-1]
    cat += client.get_events(eventid=evid, includearrivals=True)
cat.events.sort(key=lambda e: (e.preferred_origin() or e.origins[0]).time)
cat.write(str(out / "scsn_events.xml"), format="QUAKEML")

counts = collections.Counter(
    (p.waveform_id.network_code, p.waveform_id.station_code)
    for e in cat for p in e.picks if (p.phase_hint or "").upper().startswith("P"))
inv_hh = client.get_stations(starttime=T0, endtime=T1, channel="HH?", latitude=33.92,
                             longitude=-117.94, maxradius=1.0, level="channel")
has_hh = {(n.code, s.code) for n in inv_hh for s in n}
chosen = [k for k, _ in counts.most_common() if k in has_hh][:16]
st, inv, missing = Stream(), None, []
for net, sta in chosen:
    try:
        w = client.get_waveforms(net, sta, "*", "HH?", T0, T1)
        i = client.get_stations(network=net, station=sta, channel="HH?", starttime=T0,
                                endtime=T1, level="response")
    except FDSNNoDataException as exc:  # other errors stop the download
        missing.append([net, sta, type(exc).__name__])
        continue
    st += w  # waveforms are kept only with their station metadata
    inv = i if inv is None else inv + i
st.write(str(out / "waveforms.mseed"), format="MSEED")
inv.write(str(out / "stations.xml"), format="STATIONXML")

(out / "sc2014_hash_ABCD_so.focmec.scedc").write_bytes(
    get(FTP + "Socal_focal/sc2014_hash_ABCD_so.focmec.scedc").read())
(out / "NOTES_hys_1981_2022_rev_A.pdf").write_bytes(
    get(FTP + "Socal_DD/NOTES_hys_1981_2022_rev_A.pdf").read())
REL = FTP + "Socal_DD/sc_1981_2025_1d_3d_gc_soda_noqb_10_1_SCSN.gc"
kept = []
with get(REL) as resp:
    for raw in resp:
        r = raw.decode(errors="replace").split()
        if len(r) < 9 or r[0] != "2014" or r[1].lstrip("0") not in ("3", "4"):  # months are zero-padded
            continue
        day = (int(r[1]), int(r[2]))
        if not ((3, 28) <= day <= (4, 1)):
            continue
        lat, lon = float(r[7]), float(r[8])
        if BOX["minlatitude"] <= lat <= BOX["maxlatitude"] and \
                BOX["minlongitude"] <= lon <= BOX["maxlongitude"]:
            kept.append(raw.decode(errors="replace").rstrip("\n"))
(out / "relocated_lahabra.gc").write_text("\n".join(kept) + "\n")
(out / "mainshock_ci15481673.geojson").write_bytes(
    get("https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=ci15481673&format=geojson").read())
log = {"window": [str(T0), str(T1)], "box": BOX, "events": len(cat),
       "picks": sum(len(e.picks) for e in cat), "stations": [".".join(c) for c in chosen],
       "p_pick_counts": {".".join(c): counts[c] for c in chosen}, "traces": len(st),
       "missing": missing, "relocated_file": REL, "relocated_rows": len(kept),
       "fetched": str(UTCDateTime())}
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
