# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Overview maps: regional stations and the district with mines, permit areas and ComCat events."""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import BOX, DATA, FIG, MINES, OUT, permit_polygons

ev = pd.read_csv(OUT / "comcat_events_classified.csv", parse_dates=["time"])
allc = pd.read_csv(DATA / "comcat" / "comcat.csv")
rows = [l.strip().split("|") for l in open(DATA / "stations" / "stations_look.txt") if not l.startswith("#")]
st = pd.DataFrame([(r[0], r[1], float(r[2]), float(r[3]), r[6][:10], r[7][:10]) for r in rows],
                  columns=["network", "station", "latitude", "longitude", "start", "end"])
cur = st[(st.end == "") | (st.end >= "2024-01-01")]
cur = cur[~cur.network.isin(["NP", "RE", "YH"])]
fig = plt.figure(figsize=(13, 6.2), layout="constrained")
a = fig.add_subplot(1, 2, 1)
a.scatter(cur.longitude, cur.latitude, marker="^", s=18, c="0.4", label="stations active since 2024 (BH/HH/EH)")
loc = st[st.station.isin(["GAWY", "SVWY", "FMC", "BRWY"]) & (st.network == "UU")]
a.scatter(loc.longitude, loc.latitude, marker="^", s=40, c="C3", label="UU GAWY, SVWY (2018-), FMC, BRWY (to 2023)")
for s in cur.itertuples():
    if s.station in ("BW06", "PCCW", "RDMU", "BMUT", "AHID", "HWUT", "MOFF", "LHUT", "MCU"):
        a.annotate(f"{s.network}.{s.station}", (s.longitude, s.latitude), fontsize=7, xytext=(3, 3), textcoords="offset points")
b = BOX
a.plot([b["lon"][0], b["lon"][1], b["lon"][1], b["lon"][0], b["lon"][0]], [b["lat"][0], b["lat"][0], b["lat"][1], b["lat"][1], b["lat"][0]], "k-", lw=1)
for r in (1.0, 1.65):
    th = np.linspace(0, 2 * np.pi, 200)
    a.plot(-109.8 + r * np.sin(th) / np.cos(np.radians(41.6)), 41.6 + r * np.cos(th), "k:", lw=0.7)
    a.text(-109.8, 41.6 + r + 0.03, f"{r}°", fontsize=7, ha="center")
a.set(xlim=(-112.3, -107.3), ylim=(39.8, 43.4), xlabel="longitude", ylabel="latitude", title="Stations and the study box (rings: 1° and the 1.65° waveform radius)")
a.set_aspect(1 / np.cos(np.radians(41.6)))
a.legend(fontsize=7, loc="lower left")
a = fig.add_subplot(1, 2, 2)
cols = {"Big Island": "C2", "WESTVACO": "C0", "GRANGER": "C4", "SOLVAY SODA ASH JOINT VENTURE": "C3", "Solvay Soda Ash Joint Venture": "C3", "TATA CHEMICALS (SODA ASH) PARTNERS": "C1"}
for permit, name, comp, rings in permit_polygons():
    if name not in cols and comp not in cols:
        continue
    col = cols.get(name, cols.get(comp))
    for i, r in enumerate(rings):
        a.fill(r[:, 0], r[:, 1], color=col, alpha=0.12, lw=0)
        a.plot(r[:, 0], r[:, 1], color=col, lw=1, label=f"{permit} {name.title()[:28]}" if i == 0 else None)
sc = a.scatter(ev.longitude, ev.latitude, c=ev.time.dt.year, s=8 + 6 * (ev.mag - 1) ** 2, cmap="viridis", edgecolor="k", lw=0.3, zorder=5)
plt.colorbar(sc, ax=a, label="year", shrink=0.7)
ex = allc[allc.type.isin(["mining explosion", "explosion", "quarry blast"])]
a.scatter(ex.longitude, ex.latitude, marker="x", c="k", s=25, zorder=6, label="ComCat explosions")
for big in ("uu50109970", "uu50194715"):
    r = ev[ev.id == big].iloc[0]
    a.scatter(r.longitude, r.latitude, marker="*", s=220, c="r", edgecolor="k", zorder=7)
    a.annotate(f"{r.time:%Y-%m-%d} M{r.mag:.1f}", (r.longitude, r.latitude), fontsize=8, xytext=(6, -10), textcoords="offset points")
a.scatter(MINES.longitude, MINES.latitude, marker="s", c="w", edgecolor="k", s=40, zorder=8, label="mine sites (MSHA, OSM)")
for m in MINES.itertuples():
    a.annotate(m.name, (m.longitude, m.latitude), fontsize=7, xytext=(4, 4), textcoords="offset points", zorder=9)
a.scatter(loc.longitude, loc.latitude, marker="^", s=60, c="C3", edgecolor="k", zorder=8)
for s in loc.drop_duplicates("station").itertuples():
    a.annotate(s.station, (s.longitude, s.latitude), fontsize=8, xytext=(4, -9), textcoords="offset points")
a.scatter([-109.86], [41.545], marker="o", c="k", s=12)
a.annotate("Little America", (-109.86, 41.545), fontsize=7, xytext=(-10, -12), textcoords="offset points")
a.set(xlim=(-110.12, -109.45), ylim=(41.36, 41.84), xlabel="longitude", ylabel="latitude", title="ComCat events 1985–2026 (size ∝ M) and WDEQ trona permit areas")
a.set_aspect(1 / np.cos(np.radians(41.6)))
a.legend(fontsize=6.5, loc="lower left")
fig.savefig(FIG / "overview_map.png", dpi=150)
