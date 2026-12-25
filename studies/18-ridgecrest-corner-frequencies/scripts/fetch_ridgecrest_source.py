# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 16 data: two co-located M3 Ridgecrest aftershocks (Shearer et al. 2024, BSSA).

Fetches from SCEDC FDSN: the two events with the network's picks (QuakeML), StationXML with
responses for the 16 stations the paper uses (12 for P, 9 for S), and three-component
waveforms from 60 s before to 120 s after each origin. Run: python -I fetch.py OUTDIR
"""
import json
import sys
from pathlib import Path

from obspy import Catalog, Inventory, Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
client = Client("SCEDC", timeout=180, user_agent=UA)
EVENTS = ["38471103", "38483215"]
# Shearer et al. (2024), Data analysis: P stations (12) and S stations (9).
CHANNELS = {
    ("PB", "B916"): "EH?", ("PB", "B917"): "EH?", ("PB", "B918"): "EH?", ("PB", "B921"): "EH?",
    ("CI", "CCA"): "HH?", ("CI", "CCC"): "HH?", ("CI", "CGO"): "HH?", ("CI", "CLC"): "HH?",
    ("CI", "CWC"): "HH?", ("CI", "DAW"): "HH?", ("CI", "DTP"): "HH?", ("CI", "JRC2"): "HH?",
    ("CI", "ISA"): "HH?", ("CI", "LRL"): "HH?", ("CI", "SRT"): "HH?", ("CI", "TEH"): "HH?",
}
log = {"service": "https://service.scedc.caltech.edu/fdsnws", "events": {}, "missing": []}
cat = Catalog()
st = Stream()
inv = Inventory(networks=[], source="SCEDC")
for evid in EVENTS:
    ev = client.get_events(eventid=evid, includearrivals=True)[0]
    cat.append(ev)
    t0 = (ev.preferred_origin() or ev.origins[0]).time
    log["events"][evid] = {"origin_time": str(t0), "picks": len(ev.picks),
                           "magnitudes": [(m.magnitude_type, m.mag) for m in ev.magnitudes]}
    for (net, sta), cha in CHANNELS.items():
        try:
            st += client.get_waveforms(net, sta, "*", cha, t0 - 60, t0 + 120)
        except FDSNNoDataException as exc:  # no data; other errors stop the download
            log["missing"].append([evid, net, sta, type(exc).__name__])
t_first = min(UTCDateTime(v["origin_time"]) for v in log["events"].values())
t_last = max(UTCDateTime(v["origin_time"]) for v in log["events"].values())
for (net, sta), cha in CHANNELS.items():
    inv += client.get_stations(network=net, station=sta, channel=cha, starttime=t_first - 60,
                               endtime=t_last + 120, level="response")
cat.write(str(out / "events.xml"), format="QUAKEML")
inv.write(str(out / "stations.xml"), format="STATIONXML")
st.write(str(out / "waveforms.mseed"), format="MSEED")
log["traces"] = len(st)
log["channels"] = sorted({tr.id for tr in st})
log["fetched"] = str(UTCDateTime())
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps({k: v for k, v in log.items() if k != "channels"}, indent=1), len(log["channels"]))
