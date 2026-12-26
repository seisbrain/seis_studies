# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Write SCEDC dataselect POST bodies: M>=1.0 events, HH stations within 0.65 deg of Trona,
window origin-10 s to origin+35 s. One file per batch of 50 events."""
import numpy as np, pandas as pd
from pathlib import Path
import seis
from seis import core

LAT0, LON0, RMAX = 35.76, -117.37, 0.65
inv = seis.read_inventory("data/stations_1deg.xml")
ch = core.channel_table(inv)
ch = ch[ch.channel.str[:2].isin(["HH"])]  # PB EH and the rest are not archived at SCEDC
d = np.hypot(ch.latitude - LAT0, (ch.longitude - LON0) * np.cos(np.radians(LAT0)))
ch = ch[d <= RMAX]
stas = ch.drop_duplicates(["network", "station", "location", "channel"])[["network", "station", "location"]].drop_duplicates()
stas = stas.assign(band=[ "HH" if ((ch.network==n)&(ch.station==s)&(ch.channel.str[:2]=="HH")).any() else "EH" for n,s in zip(stas.network, stas.station)])
print(len(stas), "stations:", " ".join(stas.network + "." + stas.station))
o = pd.read_pickle("results/tables_scedc/origins.pkl").query("preferred")
ev = pd.read_pickle("results/tables_scedc/events.pkl")
m = pd.read_pickle("results/tables_scedc/magnitudes.pkl").set_index("event_id").magnitude
eq = ev[ev.event_type == "earthquake"].event_id
o = o[o.event_id.isin(eq)].assign(mag=lambda x: x.event_id.map(m))
sel = o[o.mag >= 1.0].sort_values("time")
print(len(sel), "events with M >= 1.0")
out = Path("data/waveform_requests"); out.mkdir(exist_ok=True)
sel[["event_id", "time", "latitude", "longitude", "depth", "mag"]].to_csv(out / "events.csv", index=False)
for k in range(0, len(sel), 50):
    lines = []
    for t in sel.time.iloc[k:k + 50]:
        t0 = (t - pd.Timedelta("10s")).strftime("%Y-%m-%dT%H:%M:%S.%f")
        t1 = (t + pd.Timedelta("35s")).strftime("%Y-%m-%dT%H:%M:%S.%f")
        for r in stas.itertuples():
            # SCEDC's POST dataselect returns nothing for wildcard channels (HH?): list them.
            for comp in "ZNE":
                lines.append(f"{r.network} {r.station} {r.location or '--'} {r.band}{comp} {t0} {t1}")
    (out / f"req_{k // 50:03d}.txt").write_text("\n".join(lines) + "\n")
print(len(list(out.glob("req_*.txt"))), "request files")
