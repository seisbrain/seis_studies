# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Location comparison figures and numbers: ComCat/UUSS, seis Hypoinverse, seis NonLinLoc, depth resolution."""

import json
import pickle
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DETAIL_START, FIG, MINES, OUT, km_xy, load_tables, permit_polygons
from seis import core
from seis.core import proj

tables, cid = load_tables()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
nl = pickle.load(open(OUT / "nll.pkl", "rb"))
uu = tables.origins[tables.origins.preferred].set_index("event_id")
uu = uu[uu.time >= DETAIL_START]
H = hyp["results"]["free_terms"]
HF = hyp["results"]["fixed_terms"]
ntb = core.to_tables(nl["runs"]["terms"])
N = ntb.origins[ntb.origins.preferred & ntb.origins.method_id.str.contains("nonlinloc")].set_index("event_id")
SURF = 1990.0  # m above sea level (Hypoinverse depth datum, median)
MINE_BSL = -(SURF - 480.0)

summ = {}
def epi(a, b):
    j = a[["latitude", "longitude"]].join(b[["latitude", "longitude"]], rsuffix="_b", how="inner")
    x, y = km_xy(j.latitude, j.longitude)
    xb, yb = km_xy(j.latitude_b, j.longitude_b)
    return np.hypot(x - xb, y - yb)

for name, (a, b) in {"nll_vs_hypo": (N, H), "nll_vs_uu": (N, uu), "hypo_vs_uu": (H, uu), "hypofixed_vs_uu": (HF, uu)}.items():
    h = epi(a, b)
    summ[name] = {"n": int(len(h)), "epicentre_km_p5_50_90": np.percentile(h, [5, 50, 90]).round(2).tolist()}
summ["nll_depth_bsl_p5_50_95"] = np.percentile(N.depth, [5, 50, 95]).round(0).tolist()
summ["nll_depth_below_surface_median_m"] = float(np.median(N.depth + SURF))
summ["nll_rms_median"] = float(N.standard_error.median())
summ["nll_ellipse_semimajor_m_median"] = float(N.max_horizontal_uncertainty.median())
summ["nll_depth_uncertainty_m_median"] = float(N.depth_uncertainty.median())

# scatter depth distribution per event (relative to the surface)
a = nl["arrays"]
P = proj.Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 41.6 -109.8 0.0")
ids = np.array(nl["event_ids"])
sc = a["scatter"]
ev = a["scatter_event"]
q = []
for k in np.unique(ev):
    z = sc[ev == k, 2]
    q.append((ids[k], *np.percentile(z, [16, 50, 84]), np.mean((z > MINE_BSL - 500) & (z < MINE_BSL + 500))))
Q = pd.DataFrame(q, columns=["event_id", "z16", "z50", "z84", "p_mine_pm500"]).set_index("event_id")
Q["width68"] = Q.z84 - Q.z16
summ["nll_pdf_68pct_depth_width_m_median"] = float(Q.width68.median())
summ["nll_pdf_median_depth_below_surface_m"] = float((Q.z50 + SURF).median())
summ["nll_pdf_prob_within_500m_of_mine_level_median"] = float(Q.p_mine_pm500.median())
summ["nll_pdf_events_z84_above_sea_level"] = int((Q.z84 < 0).sum())
summ["nll_n_pdf_events"] = int(len(Q))

# depth scan
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
for name, col, lab in (("elev", "C0", "elevation delays only"), ("terms", "C3", "with station terms")):
    s = hyp["scan"][name]
    rms = pd.DataFrame({z: v.standard_error for z, v in s.items()})
    t = s[480.0].time
    rms = rms[rms.index.isin(t[t >= DETAIL_START].index)].dropna()
    rel = rms.sub(rms.min(axis=1), axis=0)
    z = np.array(rel.columns)
    ax[0].fill_betweenx(z / 1000, rel.quantile(0.25), rel.quantile(0.75), color=col, alpha=0.2)
    ax[0].plot(rel.median(), z / 1000, "o-", color=col, label=f"{lab} (n={len(rel)})")
ax[0].axhline(0.48, color="k", ls="--", lw=0.8)
ax[0].text(0.15, 0.6, "trona level", fontsize=8)
ax[0].invert_yaxis()
ax[0].set(xlabel="RMS above the event's best fixed depth (s)", ylabel="fixed depth below the datum (km)", title="Hypoinverse: misfit vs fixed depth", xlim=(0, 0.35))
ax[0].legend(fontsize=7)
bins = np.arange(-1.0, 16.0, 0.25)
dz = (sc[:, 2] + SURF) / 1000
ax[1].hist(dz, bins=bins, color="0.6", density=True, label="NonLinLoc PDF samples, all events")
ax[1].hist((N.depth + SURF) / 1000, bins=bins, histtype="step", color="C3", density=True, lw=1.5, label="NonLinLoc maximum likelihood")
ax[1].hist((H.depth + SURF) / 1000, bins=bins, histtype="step", color="C0", density=True, lw=1.5, label="Hypoinverse free depth")
ax[1].hist((uu.depth + SURF) / 1000, bins=np.arange(-2.0, 16.0, 0.25), histtype="step", color="k", density=True, lw=1, label="ComCat (UUSS)")
ax[1].axvline(0.48, color="k", ls="--", lw=0.8)
ax[1].axvline(0, color="g", lw=0.8)
ax[1].text(0.05, ax[1].get_ylim()[1] * 0.92, "surface", color="g", fontsize=7)
ax[1].set(xlabel="depth below the surface (km; surface 1.99 km a.s.l.)", ylabel="density", title="Depths since 2018-08", xlim=(-2, 12))
ax[1].legend(fontsize=7)
o = Q.sort_values("z50")
ax[2].errorbar(np.arange(len(o)), (o.z50 + SURF) / 1000, yerr=[(o.z50 - o.z16) / 1000, (o.z84 - o.z50) / 1000], fmt="o", ms=3, color="C3", lw=0.8)
ax[2].axhline(0.48, color="k", ls="--", lw=0.8)
ax[2].axhline(0, color="g", lw=0.8)
ax[2].invert_yaxis()
ax[2].set(xlabel="event (sorted)", ylabel="depth below the surface (km)", title="NonLinLoc PDF: median and 16–84 % per event")
fig.savefig(FIG / "depth_resolution.png", dpi=150)

# maps
fig, ax = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained")
for a_ in ax:
    for permit, name, comp, rings in permit_polygons():
        if "SOUTH SOLUTION" in name or "BENETRON" in name or "LITTLE DRY" in name:
            continue
        for r in rings:
            a_.plot(r[:, 0], r[:, 1], color="0.5", lw=0.8)
    a_.scatter(MINES.longitude, MINES.latitude, marker="s", c="w", edgecolor="k", s=35, zorder=8)
    a_.set_aspect(1 / np.cos(np.radians(41.6)))
a = ax[0]
j = uu[["latitude", "longitude"]].join(H[["latitude", "longitude"]], rsuffix="_h", how="inner").join(N[["latitude", "longitude"]].add_suffix("_n"), how="left")
for r in j.itertuples():
    a.plot([r.longitude, r.longitude_h], [r.latitude, r.latitude_h], color="0.6", lw=0.6)
a.scatter(j.longitude, j.latitude, s=14, c="k", label="ComCat (UUSS)")
a.scatter(j.longitude_h, j.latitude_h, s=14, c="C0", label="seis Hypoinverse, station terms")
a.scatter(j.longitude_n, j.latitude_n, s=14, marker="x", c="C3", label="seis NonLinLoc, station terms")
for m in MINES.itertuples():
    a.annotate(m.name, (m.longitude, m.latitude), fontsize=7, xytext=(4, 4), textcoords="offset points")
a.set(xlim=(-110.06, -109.6), ylim=(41.42, 41.8), title="Epicentres since 2018-08 (lines: ComCat → Hypoinverse)", xlabel="longitude", ylabel="latitude")
a.legend(fontsize=7, loc="lower left")
a = ax[1]
la = j[(j.latitude.between(41.53, 41.60)) & (j.longitude.between(-109.93, -109.83))]
sel = (sc[:, 0] > -12000) & (sc[:, 0] < 0) & (sc[:, 1] < -1000) & (sc[:, 1] > -9000)
lat_s, lon_s = P.to_latlon(sc[sel, 0], sc[sel, 1]) if hasattr(P, "to_latlon") else (None, None)
if lat_s is not None:
    a.scatter(lon_s, lat_s, s=0.3, c="0.75", rasterized=True, label="NonLinLoc PDF samples")
a.scatter(la.longitude, la.latitude, s=16, c="k", label="ComCat")
a.scatter(la.longitude_h, la.latitude_h, s=16, c="C0", label="Hypoinverse")
a.scatter(la.longitude_n, la.latitude_n, s=16, marker="x", c="C3", label="NonLinLoc")
a.set(xlim=(-109.95, -109.80), ylim=(41.52, 41.62), title=f"Little America cluster ({len(la)} events)", xlabel="longitude")
a.legend(fontsize=7)
fig.savefig(FIG / "locations_map.png", dpi=150)
summ["little_america_n"] = int(len(la))
for k, (lo, la_) in {"uu": ("longitude", "latitude"), "hypo": ("longitude_h", "latitude_h"), "nll": ("longitude_n", "latitude_n")}.items():
    x, y = km_xy(la[la_], la[lo])
    summ[f"little_america_{k}_spread_km_iqr_ew_ns"] = [round(float(np.subtract(*np.nanpercentile(x, [75, 25]))), 2), round(float(np.subtract(*np.nanpercentile(y, [75, 25]))), 2)]
    summ[f"little_america_{k}_centroid"] = [round(float(np.nanmedian(la[la_])), 4), round(float(np.nanmedian(la[lo])), 4)]
(OUT / "location_summary.json").write_text(json.dumps(summ, indent=1))
Q.to_csv(OUT / "nll_depth_pdf.csv")
print(json.dumps(summ, indent=1))
