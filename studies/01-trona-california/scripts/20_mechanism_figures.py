# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Focal mechanism figures: Kagan angles against SCSN, beachball map, P/T axis azimuths."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy.imaging.beachball import beach
from common import *

a = pd.read_pickle(OUT / "hash_scsn.pkl"); aj = pd.read_pickle(OUT / "hash_scsn_vs_scsn.pkl")
b = pd.read_pickle(OUT / "hash_wf.pkl"); bj = pd.read_pickle(OUT / "hash_wf_vs_scsn.pkl")
# HASH from waveform polarities vs HASH from SCSN polarities (same events)
ab = a.merge(b, on="event_id", suffixes=("_s", "_w"))
ab["kagan"] = [kagan_angle((r.strike_1_s, r.dip_1_s, r.rake_1_s), (r.strike_1_w, r.dip_1_w, r.rake_1_w)) for r in ab.itertuples()]
res = {"wf_vs_scsnpol": {"n": len(ab), "kagan_median": float(ab.kagan.median()),
       "kagan_median_AB_both": float(ab[ab.quality_s.isin(["A", "B"]) & ab.quality_w.isin(["A", "B"])].kagan.median()) if len(ab) else None}}
fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
bins = np.arange(0, 125, 5)
for ax, j, title in ((axs[0], aj, "HASH (SCSN polarities) vs SCSN"), (axs[1], bj, "HASH (seis polarities) vs SCSN"), (axs[2], ab, "HASH: seis vs SCSN polarities")):
    q = j["quality"] if "quality" in j else j["quality_w"]
    ax.hist([j.kagan[q.isin(["A", "B"])], j.kagan[q == "C"], j.kagan[q == "D"]], bins=bins, stacked=True,
            color=["C0", "C1", "0.65"], label=["A–B", "C", "D"])
    ax.axvline(j.kagan.median(), color="k", ls="--", lw=1)
    ax.set(title=f"{title}\nn={len(j)}, median {j.kagan.median():.0f}°", xlabel="Kagan angle (°)")
axs[0].set_ylabel("mechanisms"); axs[0].legend(fontsize=8)
fig.savefig(FIG / "mechanism_kagan.png", dpi=150)

# beachball map of A-C mechanisms (SCSN polarities, relocated hypocentres)
g = load_tables("tables_grow").origins.query("preferred").set_index("event_id")
good = a[a.quality.isin(["A", "B", "C"])].join(g[["latitude", "longitude", "depth"]], on="event_id")
# HASH leaves the principal axes empty: compute P and T from the planes
axes = np.array([pt_axes(r.strike_1, r.dip_1, r.rake_1) for r in good.itertuples()])
good = good.assign(p_azimuth=axes[:, 0], p_plunge=axes[:, 1], t_azimuth=axes[:, 2], t_plunge=axes[:, 3])
fig, ax = plt.subplots(figsize=(8.5, 8.5), layout="constrained")
draw_faults(ax, "km"); draw_2019(ax, "km")
x, y = xy(good.latitude, good.longitude)
def style(rake):
    r = (rake + 180) % 360 - 180
    return "C3" if 30 <= r <= 150 else ("C0" if -150 <= r <= -30 else "C2")
for xi, yi, r in zip(x, y, good.itertuples()):
    ax.add_collection(beach((r.strike_1, r.dip_1, r.rake_1), xy=(xi, yi), width=1.5, linewidth=0.4, facecolor=style(r.rake_1), zorder=5))
ax.plot(0, 0, "r*", ms=12)
ax.set(xlim=(-33, 28), ylim=(-30, 30), aspect="equal", xlabel="km east of Trona", ylabel="km north of Trona",
       title=f"HASH mechanisms, quality A–C (n={len(good)}), SCSN polarities, GrowClust locations\ngreen strike-slip, blue normal, red reverse (rake of plane 1)")
fig.savefig(FIG / "mechanism_map.png", dpi=150)
# P and T axes azimuths
fig, axs = plt.subplots(1, 2, figsize=(9, 4), subplot_kw={"projection": "polar"}, layout="constrained")
for ax, col, name in ((axs[0], "p_azimuth", "P axes"), (axs[1], "t_azimuth", "T axes")):
    az = np.radians(np.concatenate([good[col] % 180, good[col] % 180 + 180]))
    ax.hist(az, bins=36, color="0.4"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_title(f"{name} azimuths (A–C, n={len(good)})")
fig.savefig(FIG / "mechanism_axes.png", dpi=150)
sty = good.rake_1.map(style).map({"C3": "reverse", "C0": "normal", "C2": "strike-slip"})
res["A-C"] = {"n": len(good), "styles": sty.value_counts().to_dict(),
              "p_az_circ_mean": float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(good.p_azimuth))))) / 2 % 180),
              "t_az_circ_mean": float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(good.t_azimuth))))) / 2 % 180),
              "p_plunge_median": float(good.p_plunge.median()), "t_plunge_median": float(good.t_plunge.median())}
json.dump(res, open(OUT / "mechanism_figs.json", "w"), indent=1); print(json.dumps(res, indent=1))
