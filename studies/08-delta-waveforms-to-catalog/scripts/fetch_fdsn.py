# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch one small real Northern California event from NCEDC: catalog with picks, StationXML, waveforms.
Run: python -I fetch_fdsn.py OUTDIR"""
import sys
from pathlib import Path

from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
nc = Client("NCEDC", timeout=120, user_agent=UA)
cat = nc.get_events(starttime=UTCDateTime("2023-01-01"), endtime=UTCDateTime("2023-12-31"),
                    minmagnitude=3.5, maxmagnitude=4.5, minlatitude=37.0, maxlatitude=38.5,
                    minlongitude=-122.5, maxlongitude=-121.0, orderby="magnitude")
print(len(cat), "candidate events")
for ev in cat[:5]:
    full = nc.get_events(eventid=ev.resource_id.id.split("/")[-1].split("=")[-1], includearrivals=True)
    e = full[0]
    print(ev.resource_id, e.preferred_origin().time, e.magnitudes[0].mag, len(e.picks), "picks", len(e.focal_mechanisms), "mechs")
    if len(e.picks) >= 20:
        break
full.write(str(out / "event.xml"), format="QUAKEML")
o = e.preferred_origin()
stas = sorted({(p.waveform_id.network_code, p.waveform_id.station_code) for p in e.picks if p.waveform_id.network_code in ("NC", "BK")})
print(len(stas), "NC/BK stations with picks")
inv = None
from obspy import Stream

st = Stream()
picked = []
for net, sta in stas:
    if len(picked) >= 12:
        break
    try:
        s = nc.get_waveforms(net, sta, "*", "HH?,EH?,HN?", o.time - 30, o.time + 90)
        i = nc.get_stations(network=net, station=sta, channel="HH?,EH?,HN?", starttime=o.time, endtime=o.time + 1, level="response")
    except FDSNNoDataException as exc:  # other errors stop the download
        print("skip", net, sta, type(exc).__name__)
        continue
    st += s
    inv = i if inv is None else inv + i
    picked.append(sta)
st.write(str(out / "waveforms.mseed"), format="MSEED")
inv.write(str(out / "stations.xml"), format="STATIONXML")
print("stations", picked, "traces", len(st))
