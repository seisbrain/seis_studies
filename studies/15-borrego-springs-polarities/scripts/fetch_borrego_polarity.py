# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 13 data: first-motion polarities of the 2016 Mw 5.2 Borrego Springs aftershocks.

Reference mechanisms: SCSN HASH catalog for 2016 (Yang, Hauksson & Shearer 2012 method;
file sc2016_hash_ABCD_so.focmec.scedc from SCEDC). Selection: 2016-06-10T08:00 to
2016-06-13T00:00, within 15 km of 33.43 N 116.44 W, quality A or B, M >= 1.5 and >= 15 P
first motions. Fetches the mechanism file, each event's QuakeML with analyst picks (SCEDC
FDSN), the vertical channel of every P-picked instrument from 10 s before to 30 s after the
origin, and StationXML with responses. Run: python -I fetch.py OUTDIR
"""
import json
import math
import sys
import urllib.request
from pathlib import Path

from obspy import Catalog, Inventory, Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
URL = ("https://scedc.caltech.edu/ftp/catalogs/hauksson/Socal_focal/"
       "sc2016_hash_ABCD_so.focmec.scedc")
raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": UA}), timeout=300).read()
(out / "sc2016_hash_ABCD_so.focmec.scedc").write_bytes(raw)

T0, T1 = UTCDateTime("2016-06-10T08:00:00"), UTCDateTime("2016-06-13T00:00:00")
LAT, LON = 33.43, -116.44
selected = []
for line in raw.decode().splitlines():
    r = line.split()
    yr, mo, dy, hr, mi = (int(x) for x in r[:5])
    t = UTCDateTime(yr, mo, dy, hr, 0) + 60 * mi + float(r[5])  # the file has minute -1 rows
    km = math.hypot((float(r[7]) - LAT) * 111.19,
                    (float(r[8]) - LON) * 111.19 * math.cos(math.radians(LAT)))
    if T0 <= t < T1 and km < 15 and r[-1] in "AB" and float(r[10]) >= 1.5 and int(r[16]) >= 15:
        selected.append(line)
(out / "selected_mechanisms.txt").write_text("\n".join(selected) + "\n")

client = Client("SCEDC", timeout=300, user_agent=UA)
cat, st, missing, chans = Catalog(), Stream(), [], set()
for line in selected:
    evid = line.split()[6]
    ev = client.get_events(eventid=evid, includearrivals=True)[0]
    cat.append(ev)
    t0 = (ev.preferred_origin() or ev.origins[0]).time
    bulk = set()
    for p in ev.picks:
        w = p.waveform_id
        if (p.phase_hint or "").upper().startswith("P") and w.channel_code:
            # UTCDateTime is not hashable in ObsPy 1.5: collect the codes, add the window after.
            bulk.add((w.network_code, w.station_code, w.location_code or "--",
                      w.channel_code[:2] + "Z"))
    try:
        got = client.get_waveforms_bulk([(*b, t0 - 10, t0 + 30) for b in sorted(bulk)])
        st += got
        chans |= {(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
                  for tr in got}
    except FDSNNoDataException as exc:  # other errors stop the download
        missing.append([evid, type(exc).__name__])
inv = Inventory(networks=[], source="SCEDC")
nets = sorted({c[0] for c in chans})
for net in nets:
    stas = ",".join(sorted({c[1] for c in chans if c[0] == net}))
    inv += client.get_stations(network=net, station=stas, channel="HHZ,EHZ,HNZ,BHZ,HLZ,ENZ",
                               starttime=T0, endtime=T1, level="response")
cat.write(str(out / "events.xml"), format="QUAKEML")
st.write(str(out / "waveforms.mseed"), format="MSEED")
inv.write(str(out / "stations.xml"), format="STATIONXML")
log = {"mechanism_file": URL, "selection": "see docstring", "events": len(cat),
       "picks": sum(len(e.picks) for e in cat), "traces": len(st),
       "channels": len(chans), "missing": missing, "fetched": str(UTCDateTime())}
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
