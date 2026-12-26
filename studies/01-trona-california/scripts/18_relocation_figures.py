# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Maps and cross-sections of the relocations; GrowClust vs HypoDD; bootstrap uncertainties."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
from common import OUT, geology, load_tables, plot_data, rotate, xy

hyp = load_tables("tables_hypo").origins.query("preferred").set_index("event_id")
hyp = hyp[hyp.method_id.astype(str).str.contains("hypoinverse")]  # the located ones
g = pd.read_pickle(OUT / "growclust_table.pkl").set_index("event_id")
h = pd.read_pickle(OUT / "hypodd_table.pkl").set_index("event_id")
mag = load_tables("tables_clean").magnitudes.set_index("event_id").magnitude
sets = {
    "Hypoinverse (absolute)": hyp,
    "GrowClust": g[g.relocated],
    "HypoDD": h[h.relocated],
}
AZ = 145.0  # strike of the 2019 M7.1 rupture zone here (towards SE)
C = xy(35.73, -117.56)  # profile centre, km from Trona


def xyz(d):
    x, y = xy(d.latitude, d.longitude)
    return x, y, d.depth.to_numpy() / 1000


pos = [-16, -8, 0, 8, 16]
maps, along, across = {}, {}, {}
for name, d in sets.items():
    x, y, z = xyz(d)
    maps[name] = [x, y, z]
    al, ac = rotate(x - C[0], y - C[1], AZ)
    m = np.abs(ac) < 3
    along[name] = [al[m], z[m]]
    if name != "Hypoinverse (absolute)":
        across[name] = []
        for p0 in pos:
            m = np.abs(al - p0) < 4
            across[name].append([ac[m], z[m]])
a = np.radians(AZ)
profile = [[C[0] + k * 25 * np.sin(a), C[1] + k * 25 * np.cos(a)] for k in (-1, 1)]
plot_data("relocation_maps", maps=maps, profile=profile, **geology(True))
plot_data("section_along", series=along)
plot_data("sections_across", positions=pos, series=across)
# GrowClust vs HypoDD differences, and bootstrap uncertainties
j = g[g.relocated][["latitude", "longitude", "depth"]].join(
    h[h.relocated][["latitude", "longitude", "depth"]], rsuffix="_h", how="inner"
)
x0, y0 = xy(j.latitude, j.longitude)
x1, y1 = xy(j.latitude_h, j.longitude_h)
dh = np.hypot(x1 - x0, y1 - y0) * 1000
dz = j.depth_h - j.depth
gr = g[g.relocated & (g.cluster_size >= 2)]

plot_data(
    "relocator_comparison",
    horizontal=np.clip(dh, 0, 2000),
    vertical=np.clip(dz, -2000, 2000),
    east=np.clip(gr.horizontal_uncertainty, 0, 1000),
    depth=np.clip(gr.depth_uncertainty, 0, 1000),
)
res = {
    "n_both": len(j),
    "dh_m": pd.Series(dh).quantile([0.5, 0.9]).round(0).to_dict(),
    "dz_m": pd.Series(dz.to_numpy()).quantile([0.1, 0.5, 0.9]).round(0).to_dict(),
    "dz_abs_median_m": float(np.median(np.abs(dz))),
}
for name, d in sets.items():
    x, y, z = xyz(d)
    res[f"depth_q_{name}"] = pd.Series(z).quantile([0.05, 0.5, 0.95]).round(2).to_dict()
# width and apparent dip of the zone in each across-strike section (events within 4 km of the zone axis)
for name in ("Hypoinverse (absolute)", "GrowClust", "HypoDD"):
    x, y, z = xyz(sets[name])
    al, ac = rotate(x - C[0], y - C[1], AZ)
    for p0 in pos:
        m = (np.abs(al - p0) < 4) & (np.abs(ac) < 4)
        sl = np.polyfit(z[m], ac[m], 1)[0]  # km across per km depth (+: deepens to SW)
        res[f"section_{name}_{p0:+d}"] = {
            "n": int(m.sum()),
            "across_iqr_km": round(
                float(np.subtract(*np.quantile(ac[m], [0.75, 0.25]))), 2
            ),
            "apparent_dip_deg": round(float(np.degrees(np.arctan2(1, abs(sl)))), 0),
            "dips_to": "SW" if sl > 0 else "NE",
        }
json.dump(res, open(OUT / "relocator_comparison.json", "w"), indent=1)
print(json.dumps(res, indent=1))
