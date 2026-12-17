# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Maps and cross-sections of the relocations; GrowClust vs HypoDD; bootstrap uncertainties."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

hyp = load_tables("tables_hypo").origins.query("preferred").set_index("event_id")
g = pd.read_pickle(OUT / "growclust_table.pkl").set_index("event_id")
h = pd.read_pickle(OUT / "hypodd_table.pkl").set_index("event_id")
mag = load_tables("tables_clean").magnitudes.set_index("event_id").mag
sets = {"Hypoinverse (absolute)": hyp, "GrowClust": g[g.relocated], "HypoDD": h[h.relocated]}
AZ = 145.0  # strike of the 2019 M7.1 rupture zone here (towards SE)
C = xy(35.73, -117.56)  # profile centre, km from Trona

def xyz(d):
    x, y = xy(d.latitude, d.longitude); return x, y, d.depth.to_numpy() / 1000

fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained", sharex=True, sharey=True)
for ax, (name, d) in zip(axs, sets.items()):
    x, y, z = xyz(d)
    draw_faults(ax, "km"); draw_2019(ax, "km")
    sc = ax.scatter(x, y, s=1.5, c=z, cmap="viridis_r", vmin=0, vmax=12, rasterized=True)
    ax.plot(0, 0, "r*", ms=10)
    for k, s in ((-1, "A"), (1, "A'")):
        a = np.radians(AZ); ax.annotate(s, (C[0] + k * 25 * np.sin(a), C[1] + k * 25 * np.cos(a)), fontsize=9, color="b")
    a = np.radians(AZ); ax.plot([C[0] - 25 * np.sin(a), C[0] + 25 * np.sin(a)], [C[1] - 25 * np.cos(a), C[1] + 25 * np.cos(a)], "b--", lw=0.8)
    ax.set(title=f"{name}: {len(d)} events", xlabel="km east of Trona", xlim=(-33, 28), ylim=(-30, 30), aspect="equal")
axs[0].set_ylabel("km north of Trona")
fig.colorbar(sc, ax=axs, label="depth (km b.s.l.)", shrink=0.7)
fig.savefig(FIG / "relocation_maps.png", dpi=150)

# along-strike section A-A' and across-strike sections
fig, axs = plt.subplots(3, 1, figsize=(12, 9.5), layout="constrained", sharex=True, sharey=True)
for ax, (name, d) in zip(axs, sets.items()):
    x, y, z = xyz(d)
    al, ac = rotate(x - C[0], y - C[1], AZ)
    m = np.abs(ac) < 3.0
    ax.scatter(al[m], z[m], s=1.5, c="k", alpha=0.6, rasterized=True)
    ax.set_title(f"{name}: section A (NW) – A' (SE) along the 2019 rupture zone, events within ±3 km", fontsize=10)
axs[0].invert_yaxis(); axs[-1].set_xlabel("km along A–A' (azimuth 145°) from 35.73°N 117.56°W")
axs[0].set(ylim=(14, -1), xlim=(-28, 28))
fig.savefig(FIG / "section_along.png", dpi=150)

# across-strike sections at five positions along the zone, GrowClust and HypoDD
pos = [-16, -8, 0, 8, 16]
fig, axs = plt.subplots(2, len(pos), figsize=(15, 6.5), layout="constrained", sharex=True, sharey=True)
for row, name in enumerate(["GrowClust", "HypoDD"]):
    x, y, z = xyz(sets[name])
    al, ac = rotate(x - C[0], y - C[1], AZ)
    for k, p0 in enumerate(pos):
        m = np.abs(al - p0) < 4
        axs[row, k].scatter(ac[m], z[m], s=2, c="k", alpha=0.6, rasterized=True)
        axs[row, k].set_title(f"{name}: {p0:+d} km along (±4)", fontsize=9)
axs[0, 0].invert_yaxis(); axs[0, 0].set(ylim=(14, -1), xlim=(-8, 8))
for ax in axs[:, 0]: ax.set_ylabel("depth (km)")
for ax in axs[-1]: ax.set_xlabel("km across (SW +)")  # rotate(): across points to azimuth 235 deg
for ax in axs.flat: ax.set_aspect("equal")
fig.savefig(FIG / "sections_across.png", dpi=150)

# GrowClust vs HypoDD differences, and bootstrap uncertainties
j = g[g.relocated][["latitude", "longitude", "depth"]].join(h[h.relocated][["latitude", "longitude", "depth"]], rsuffix="_h", how="inner")
x0, y0 = xy(j.latitude, j.longitude); x1, y1 = xy(j.latitude_h, j.longitude_h)
dh = np.hypot(x1 - x0, y1 - y0) * 1000; dz = (j.depth_h - j.depth)
gr = g[g.relocated & (g.cluster_size >= 2)]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
axs[0].hist(np.clip(dh, 0, 2000), bins=50, color="0.4"); axs[0].set(xlabel="epicentre difference (m, clipped 2 km)", ylabel="events", title="HypoDD − GrowClust")
axs[1].hist(np.clip(dz, -2000, 2000), bins=60, color="0.4"); axs[1].set(xlabel="depth difference (m, + HypoDD deeper)", title="HypoDD − GrowClust")
axs[2].hist(np.clip(gr.horizontal_uncertainty, 0, 1000), bins=50, histtype="step", lw=1.5, label="horizontal")
axs[2].hist(np.clip(gr.depth_uncertainty, 0, 1000), bins=50, histtype="step", lw=1.5, label="depth")
axs[2].set(xlabel="GrowClust bootstrap MAD (m, clipped 1 km)", title="GrowClust bootstrap uncertainty"); axs[2].legend(fontsize=8)
fig.savefig(FIG / "relocator_comparison.png", dpi=150)
res = {"n_both": len(j), "dh_m": pd.Series(dh).quantile([0.5, 0.9]).round(0).to_dict(), "dz_m": pd.Series(dz.to_numpy()).quantile([0.1, 0.5, 0.9]).round(0).to_dict(),
       "dz_abs_median_m": float(np.median(np.abs(dz)))}
for name, d in sets.items():
    x, y, z = xyz(d)
    res[f"depth_q_{name}"] = pd.Series(z).quantile([0.05, 0.5, 0.95]).round(2).to_dict()
# width and apparent dip of the zone in each across-strike section (events within 4 km of the zone axis)
for name in ("Hypoinverse (absolute)", "GrowClust", "HypoDD"):
    x, y, z = xyz(sets[name]); al, ac = rotate(x - C[0], y - C[1], AZ)
    for p0 in pos:
        m = (np.abs(al - p0) < 4) & (np.abs(ac) < 4)
        sl = np.polyfit(z[m], ac[m], 1)[0]  # km across per km depth (+: deepens to SW)
        res[f"section_{name}_{p0:+d}"] = {"n": int(m.sum()), "across_iqr_km": round(float(np.subtract(*np.quantile(ac[m], [0.75, 0.25]))), 2),
                                         "apparent_dip_deg": round(float(np.degrees(np.arctan2(1, abs(sl)))), 0), "dips_to": "SW" if sl > 0 else "NE"}
json.dump(res, open(OUT / "relocator_comparison.json", "w"), indent=1); print(json.dumps(res, indent=1))
