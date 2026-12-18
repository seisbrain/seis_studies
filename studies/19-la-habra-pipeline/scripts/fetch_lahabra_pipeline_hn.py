# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Strong-motion (HN?) records of the La Habra M5.1 at the story-17 stations.

The HH records of the mainshock clip within ~40 km. Run after fetch.py:
python -I fetch_hn.py <data dir>. Writes waveforms_hn_mainshock.mseed and
stations_hn.xml and adds "hn" to fetch_log.json.
"""
import json
import sys
from pathlib import Path

from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
log = json.loads((out / "fetch_log.json").read_text())
T0, T1 = UTCDateTime("2014-03-29T04:08:40"), UTCDateTime("2014-03-29T04:12:00")
client = Client("SCEDC", timeout=600, user_agent=UA)
st, inv, missing = Stream(), None, []
for code in log["stations"]:
    net, sta = code.split(".")
    try:
        w = client.get_waveforms(net, sta, "*", "HN?", T0, T1)
        i = client.get_stations(network=net, station=sta, channel="HN?", starttime=T0,
                                endtime=T1, level="response")
    except FDSNNoDataException as exc:  # other errors stop the download
        missing.append([net, sta, type(exc).__name__])
        continue
    st += w  # waveforms are kept only with their station metadata
    inv = i if inv is None else inv + i
st.write(str(out / "waveforms_hn_mainshock.mseed"), format="MSEED")
inv.write(str(out / "stations_hn.xml"), format="STATIONXML")
log["hn"] = {"window": [str(T0), str(T1)], "traces": len(st),
             "channels": sorted({tr.id for tr in st}), "missing": missing,
             "fetched": str(UTCDateTime())}
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log["hn"], indent=1))
