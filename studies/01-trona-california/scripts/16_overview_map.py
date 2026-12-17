# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Overview map: SCSN catalog, stations, Quaternary faults (CGS), 2019 ruptures (historic traces)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from seis import core
from common import *

wide = pd.read_csv(ROOT / "data/comcat_wide.csv"); wide = wide[wide.type == "earthquake"]
box = pd.read_csv(ROOT / "data/comcat.csv"); box = box[box.type == "earthquake"]
st = core.station_table(inventory())
fig, ax = plt.subplots(figsize=(8.5, 8), layout="constrained")
draw_faults(ax); draw_2019(ax)
ax.scatter(wide.longitude, wide.latitude, s=1, c="0.75", label="ComCat outside the box", rasterized=True)
sc = ax.scatter(box.longitude, box.latitude, s=2 + 3 * (box.mag.clip(0) ** 2), c=box.depth, cmap="viridis_r", vmin=0, vmax=12, label="ComCat in the study box", rasterized=True)
ax.plot(st.longitude, st.latitude, "k^", ms=5, label="stations (1° inventory)")
for r in st.itertuples():
    if -118.1 < r.longitude < -116.8 and 35.2 < r.latitude < 36.3:
        ax.annotate(r.station, (r.longitude, r.latitude), fontsize=6, xytext=(2, 2), textcoords="offset points")
ax.plot([-117.72, -117.04, -117.04, -117.72, -117.72], [35.49, 35.49, 36.03, 36.03, 35.49], "b--", lw=1)
ax.plot(LON0, LAT0, "r*", ms=14, label="Trona")
for name, lon, lat in (("Garlock fault", -117.55, 35.47), ("Panamint Valley fault", -117.28, 36.12), ("Ridgecrest", -117.67, 35.62)):
    ax.annotate(name, (lon, lat), fontsize=8, style="italic")
big = box.sort_values("mag").tail(5)
for r in big.itertuples():
    ax.annotate(f"M{r.mag:.1f}", (r.longitude, r.latitude), fontsize=7, color="C3", xytext=(4, -8), textcoords="offset points")
fig.colorbar(sc, ax=ax, label="ComCat depth (km)", shrink=0.6)
ax.set(xlim=(-118.1, -116.8), ylim=(35.2, 36.3), xlabel="longitude", ylabel="latitude",
       title="ComCat seismicity 2024-12-16 to 2026-12-16, stations, CGS Quaternary faults\n(red: 2019 M6.4 and M7.1 ruptures, USGS ShakeMap)")
ax.set_aspect(1 / np.cos(np.radians(LAT0)))
ax.legend(fontsize=7, loc="lower right", markerscale=2)
fig.savefig(FIG / "overview_map.png", dpi=150)
