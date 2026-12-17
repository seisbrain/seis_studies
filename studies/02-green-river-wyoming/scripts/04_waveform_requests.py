# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Build one FDSN dataselect POST body per event (stations within 1.65 deg; for the 1995 and 2000 collapses also every BH channel worldwide)."""

import math
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import pandas as pd
from common import CENTER, DATA

cat = pd.read_csv(DATA / "comcat" / "comcat.csv", parse_dates=["time"])
cat["time"] = cat["time"].dt.tz_localize(None)


def dist(lat, lon, lat0=CENTER[0], lon0=CENTER[1]):
    a = math.radians
    c = math.sin(a(lat)) * math.sin(a(lat0)) + math.cos(a(lat)) * math.cos(a(lat0)) * math.cos(a(lon - lon0))
    return math.degrees(math.acos(min(1.0, c)))


rows = [l.strip().split("|") for l in open(DATA / "stations" / "stations_look.txt") if not l.startswith("#")]
st = pd.DataFrame(
    [(r[0], r[1], float(r[2]), float(r[3]), pd.Timestamp(r[6][:10]), pd.Timestamp(r[7][:10]) if r[7] else pd.Timestamp("2100-01-01")) for r in rows],
    columns=["network", "station", "latitude", "longitude", "start", "end"],
)
st["dist"] = [dist(a, b) for a, b in zip(st.latitude, st.longitude)]
# velocity sensors only; skip strong-motion-only networks and dense temporary nodes (YH line, RE arrays other than UPST)
near = st[(st.dist <= 1.65) & ~st.network.isin(["NP", "YH"]) & ~(st.network.eq("RE") & ~st.station.eq("UPST"))]
out = DATA / "waveform_requests"
out.mkdir(exist_ok=True)
lines_all = []
for ev in cat.itertuples():
    t0, t1 = ev.time - pd.Timedelta("60s"), ev.time + pd.Timedelta("150s")
    active = near[(near.start <= ev.time) & (near.end >= ev.time)].drop_duplicates(["network", "station"])
    body = []
    for s in active.itertuples():
        for band in ("HH?", "BH?", "EH?", "SH?"):
            body.append(f"{s.network} {s.station} * {band} {t0:%Y-%m-%dT%H:%M:%S} {t1:%Y-%m-%dT%H:%M:%S}")
    if ev.id in ("uu50109970", "uu50194715"):  # the 1995 and 2000 collapses: every BH channel (16_ keeps <= 450 km)
        b0, b1 = ev.time - pd.Timedelta("60s"), ev.time + pd.Timedelta("300s")
        body.append(f"* * * BH? {b0:%Y-%m-%dT%H:%M:%S} {b1:%Y-%m-%dT%H:%M:%S}")
    (out / f"{ev.id}.txt").write_text("\n".join(body) + "\n")
    lines_all.append((ev.id, len(active)))
print(pd.DataFrame(lines_all, columns=["id", "n_stations"]).n_stations.describe())
