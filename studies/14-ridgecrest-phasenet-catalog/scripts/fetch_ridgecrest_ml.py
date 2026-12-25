# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 12 data: one hour of 2019 Ridgecrest aftershocks for machine-learning picking.

Reference: Zhu et al. (2022), JGR 127, e2021JB023249 (GaMMA), whose PhaseNet picks and
GaMMA catalog are on OSF (doi:10.17605/OSF.IO/3GP72). Fetches:
- OSF: stations.csv and catalog_gamma.csv whole; picks_gamma.csv cut to the window.
- SCEDC FDSN: continuous three-component waveforms 2019-07-07T23:55 to 2019-07-08T01:05 at
  the 17 OSF station codes (one instrument each: HH, else EH, else HN), StationXML with
  responses, and the SCSN catalog with the network's picks for 2019-07-08T00:00-01:00 within 1 degree
  of (35.705 N, 117.504 W), the paper's centre.
Run: python -I fetch.py OUTDIR
"""
import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

from obspy import Catalog, Inventory, Stream, UTCDateTime
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.clients.fdsn import Client

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
OSF = {"stations.csv": "https://osf.io/download/km97w/",
       "catalog_gamma.csv": "https://osf.io/download/945dq/",
       "picks_gamma.csv": "https://osf.io/download/gwxtn/"}
T0, T1 = UTCDateTime("2019-07-07T23:55:00"), UTCDateTime("2019-07-08T01:05:00")
C0, C1 = UTCDateTime("2019-07-08T00:00:00"), UTCDateTime("2019-07-08T01:00:00")
log = {"osf": OSF, "window": [str(T0), str(T1)], "catalog_window": [str(C0), str(C1)]}

osf = out / "osf"
osf.mkdir(exist_ok=True)
for name in ("stations.csv", "catalog_gamma.csv"):
    (osf / name).write_bytes(urllib.request.urlopen(urllib.request.Request(OSF[name], headers={"User-Agent": UA}), timeout=300).read())
# The 136 MB pick file is streamed and only the picks in the waveform window are kept.
kept = 0
lo, hi = T0.strftime("%Y-%m-%dT%H:%M:%S"), T1.strftime("%Y-%m-%dT%H:%M:%S")
with urllib.request.urlopen(urllib.request.Request(OSF["picks_gamma.csv"], headers={"User-Agent": UA}), timeout=600) as resp, \
        open(osf / "picks_gamma_window.csv", "w") as fout:
    text = io.TextIOWrapper(resp, encoding="utf-8")
    header = text.readline()
    fout.write(header)
    for line in text:
        ts = line.split("\t", 2)[1]
        if lo <= ts < hi:
            fout.write(line)
            kept += 1
log["osf_picks_in_window"] = kept

# One instrument per station, by the OSF station list: HH, else EH, else HN.
bands = {}
for row in csv.DictReader(open(osf / "stations.csv"), delimiter="\t"):
    net, sta, loc, band = row["station"].split(".")
    bands.setdefault((net, sta), []).append((loc, band))
choice = {}
for key, opts in bands.items():
    for want in ("HH", "EH", "HN"):
        hit = [o for o in opts if o[1] == want]
        if hit:
            choice[key] = hit[0]
            break
log["instruments"] = {f"{n}.{s}": f"{loc}.{b}" for (n, s), (loc, b) in sorted(choice.items())}

client = Client("SCEDC", timeout=300, user_agent=UA)
st, inv, missing = Stream(), Inventory(networks=[], source="SCEDC"), []
for (net, sta), (loc, band) in sorted(choice.items()):
    try:
        w = client.get_waveforms(net, sta, loc or "--", band + "?", T0, T1)
        i = client.get_stations(network=net, station=sta, location=loc or "--",
                                channel=band + "?", starttime=T0, endtime=T1, level="response")
    except FDSNNoDataException as exc:  # other errors stop the download
        missing.append([net, sta, loc, band, type(exc).__name__])
        continue
    st += w  # waveforms are kept only with their station metadata
    inv += i
st.write(str(out / "waveforms.mseed"), format="MSEED")
inv.write(str(out / "stations.xml"), format="STATIONXML")
log.update(traces=len(st), channels=sorted({tr.id for tr in st}), missing=missing)

summary = client.get_events(starttime=C0, endtime=C1, latitude=35.705, longitude=-117.504,
                            maxradius=1.0)
cat = Catalog()
for ev in summary:
    evid = str(ev.resource_id).split("eventid=")[-1]
    cat.append(client.get_events(eventid=evid, includearrivals=True)[0])
cat.write(str(out / "scsn_catalog.xml"), format="QUAKEML")
log.update(scsn_events=len(cat), scsn_picks=sum(len(e.picks) for e in cat),
           fetched=str(UTCDateTime()))
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps({k: v for k, v in log.items() if k != "channels"}, indent=1))
