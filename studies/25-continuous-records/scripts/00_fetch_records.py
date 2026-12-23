# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Real records for scripts/02_scatter.py: the first hours of the 2014 La Habra earthquakes (study 19)
from SCEDC. Writes data/lahabra/scsn_events.xml and waveforms.mseed, unless they are there."""

import collections
from pathlib import Path

from obspy import Catalog, Stream, UTCDateTime
from obspy.clients.fdsn import Client

FOLDER = Path(__file__).resolve().parents[1] / "data" / "lahabra"
SPAN = dict(starttime=UTCDateTime("2014-03-29T03:00:00"), endtime=UTCDateTime("2014-03-29T07:00:00"))
if all((FOLDER / f).exists() for f in ("scsn_events.xml", "waveforms.mseed")):
    raise SystemExit
FOLDER.mkdir(parents=True, exist_ok=True)
client = Client("SCEDC", timeout=600, user_agent="generic-research-client/1.0")
found = client.get_events(**SPAN, minlatitude=33.82, maxlatitude=34.02, minlongitude=-118.04, maxlongitude=-117.84)
events = Catalog()
for e in found:
    events += client.get_events(eventid=str(e.resource_id).split("eventid=")[-1], includearrivals=True)
events.write(str(FOLDER / "scsn_events.xml"), format="QUAKEML")
network = client.get_stations(**SPAN, channel="HH?", latitude=33.92, longitude=-117.94, maxradius=1.0, level="channel")
there = {(n.code, s.code) for n in network for s in n}
counts = collections.Counter((p.waveform_id.network_code, p.waveform_id.station_code) for e in events for p in e.picks if (p.phase_hint or "").startswith("P"))
waves = Stream()
for code in [c for c, _ in counts.most_common() if c in there][:16]:
    waves += client.get_waveforms(*code, "*", "HH?", SPAN["starttime"], SPAN["endtime"])
waves.write(str(FOLDER / "waveforms.mseed"), format="MSEED")
print(len(events), "events,", len(waves), "records")
