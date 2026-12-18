# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Story 15 data: continuous BH data at CI.CLC and CI.SRT around the 2019 Ridgecrest mainshocks.

Reference: Boschelli, Moschetti & Sens-Schoenfelder (2021), JGR 126, e2020JB021465:
single-station autocorrelation dv/v drops at both stations after the Mw 7.1.
Fetches from SCEDC FDSN: BHZ, BHN, BHE (40 Hz) day files 2019-06-26 to 2019-08-02 (end
exclusive), StationXML with responses, and the SCSN QuakeML of the Mw 6.4 (38443183) and
Mw 7.1 (38457511) mainshocks. Run: python -I fetch.py OUTDIR
"""
import json
import sys
import time
from pathlib import Path

from obspy import Catalog, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

UA = "generic-research-client/1.0"  # no machine or user details in requests

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
client = Client("SCEDC", timeout=600, user_agent=UA)
START, END = UTCDateTime("2019-06-26"), UTCDateTime("2019-08-02")
STATIONS = ["CLC", "SRT"]
log = {"service": "https://service.scedc.caltech.edu/fdsnws", "days": {}, "nodata": []}

cat = Catalog()
for evid in ("38443183", "38457511"):
    cat += client.get_events(eventid=evid)
cat.write(str(out / "mainshocks.xml"), format="QUAKEML")
inv = client.get_stations(network="CI", station=",".join(STATIONS), channel="BH?",
                          starttime=START, endtime=END, level="response")
inv.write(str(out / "stations.xml"), format="STATIONXML")

for sta in STATIONS:
    folder = out / f"CI.{sta}"
    folder.mkdir(exist_ok=True)
    day = START
    while day < END:
        path = folder / f"CI.{sta}.BH.{day.strftime('%Y-%m-%d')}.mseed"
        if not path.exists():
            for k in range(4):
                try:
                    st = client.get_waveforms("CI", sta, "--", "BH?", day, day + 86400)
                    st.write(str(path), format="MSEED")
                    break
                except FDSNNoDataException:
                    log["nodata"].append([sta, str(day)])
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(10 * (k + 1))
        day += 86400
    log["days"][sta] = len(list(folder.glob("*.mseed")))
log["fetched"] = str(UTCDateTime())
(out / "fetch_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
