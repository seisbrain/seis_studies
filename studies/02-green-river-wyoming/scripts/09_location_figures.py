# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Location comparison figures and numbers: ComCat/UUSS, seis Hypoinverse, seis NonLinLoc, depth resolution."""

import json
import pickle
import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)

import numpy as np
import pandas as pd
from common import (
    plot_data,
    DETAIL_START,
    MINES,
    OUT,
    km_xy,
    load_tables,
    permit_polygons,
)
from seis import core
from seis.core import proj

tables, cid = load_tables()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
nl = pickle.load(open(OUT / "nll.pkl", "rb"))
uu = tables.origins[tables.origins.preferred].set_index("event_id")
uu = uu[uu.time >= DETAIL_START]
H = hyp["results"]["free_terms"]
H = H[H.index.isin(uu.index)]  # the recent window, as uu and N
HF = hyp["results"]["fixed_terms"]
ntb = core.to_tables(nl["runs"]["terms"])
N = ntb.origins[
    ntb.origins.preferred & ntb.origins.method_id.str.contains("nonlinloc")
].set_index("event_id")
SURF = 1990.0  # m above sea level (Hypoinverse depth datum, median)
MINE_BSL = -(SURF - 480.0)

summ = {}


def epi(a, b):
    j = a[["latitude", "longitude"]].join(
        b[["latitude", "longitude"]], rsuffix="_b", how="inner"
    )
    x, y = km_xy(j.latitude, j.longitude)
    xb, yb = km_xy(j.latitude_b, j.longitude_b)
    return np.hypot(x - xb, y - yb)


for name, (a, b) in {
    "nll_vs_hypo": (N, H),
    "nll_vs_uu": (N, uu),
    "hypo_vs_uu": (H, uu),
    "hypofixed_vs_uu": (HF, uu),
}.items():
    h = epi(a, b)
    summ[name] = {
        "n": int(len(h)),
        "epicentre_km_p5_50_90": np.percentile(h, [5, 50, 90]).round(2).tolist(),
    }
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
    q.append(
        (
            ids[k],
            *np.percentile(z, [16, 50, 84]),
            np.mean((z > MINE_BSL - 500) & (z < MINE_BSL + 500)),
        )
    )
Q = pd.DataFrame(
    q, columns=["event_id", "z16", "z50", "z84", "p_mine_pm500"]
).set_index("event_id")
Q["width68"] = Q.z84 - Q.z16
summ["nll_pdf_68pct_depth_width_m_median"] = float(Q.width68.median())
summ["nll_pdf_median_depth_below_surface_m"] = float((Q.z50 + SURF).median())
summ["nll_pdf_prob_within_500m_of_mine_level_median"] = float(Q.p_mine_pm500.median())
summ["nll_pdf_events_z84_above_sea_level"] = int((Q.z84 < 0).sum())
summ["nll_n_pdf_events"] = int(len(Q))

# depth scan

scan = []
for name in ("elev", "terms"):
    s = hyp["scan"][name]
    rms = pd.DataFrame({z: v.standard_error for z, v in s.items()})
    t = s[480.0].time
    rms = rms[rms.index.isin(t[t >= DETAIL_START].index)].dropna()
    rel = rms.sub(rms.min(axis=1), axis=0)
    z = np.array(rel.columns)

    scan.append(
        [z / 1000, rel.quantile(0.25), rel.median(), rel.quantile(0.75), len(rel)]
    )
bins = np.arange(-1.0, 16.0, 0.25)
hist, edges = np.histogram((sc[:, 2] + SURF) / 1000, bins=bins, density=True)
plot_data(
    "depth_resolution",
    scan=scan,
    hist=hist,
    bins=edges,
    quantiles=(Q.sort_values("z50")[["z16", "z50", "z84"]].values + SURF) / 1000,
    depths=[(df.depth + SURF) / 1000 for df in (N, H, uu)],
)
j = (
    uu[["latitude", "longitude"]]
    .join(H[["latitude", "longitude"]], rsuffix="_h", how="inner")
    .join(N[["latitude", "longitude"]].add_suffix("_n"), how="left")
)
la = j[(j.latitude.between(41.53, 41.60)) & (j.longitude.between(-109.93, -109.83))]
sel = (sc[:, 0] > -12000) & (sc[:, 0] < 0) & (sc[:, 1] < -1000) & (sc[:, 1] > -9000)
lat_s, lon_s = (
    P.to_latlon(sc[sel, 0], sc[sel, 1]) if hasattr(P, "to_latlon") else (None, None)
)

plot_data(
    "locations_map",
    events=j.values,
    little=la.values,
    pdf=[lon_s, lat_s],
    mines=MINES[["longitude", "latitude", "name"]].values,
    rings=[
        r
        for _, name, _, rings in permit_polygons()
        if not any(w in name for w in ("SOUTH SOLUTION", "BENETRON", "LITTLE DRY"))
        for r in rings
    ],
)
summ["little_america_n"] = int(len(la))
for k, (lo, la_) in {
    "uu": ("longitude", "latitude"),
    "hypo": ("longitude_h", "latitude_h"),
    "nll": ("longitude_n", "latitude_n"),
}.items():
    x, y = km_xy(la[la_], la[lo])
    summ[f"little_america_{k}_spread_km_iqr_ew_ns"] = [
        round(float(np.subtract(*np.nanpercentile(x, [75, 25]))), 2),
        round(float(np.subtract(*np.nanpercentile(y, [75, 25]))), 2),
    ]
    summ[f"little_america_{k}_centroid"] = [
        round(float(np.nanmedian(la[la_])), 4),
        round(float(np.nanmedian(la[lo])), 4),
    ]
(OUT / "location_summary.json").write_text(json.dumps(summ, indent=1))
Q.to_csv(OUT / "nll_depth_pdf.csv")
print(json.dumps(summ, indent=1))
