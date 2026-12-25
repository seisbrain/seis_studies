# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Numbers of the report that no earlier script wrote out.

Added after the run, so every number on the page comes from a committed
script. It reads the ComCat CSV, the 2019 rupture traces and the tables of the
earlier scripts, and writes results/report_checks.json:

- the sub-areas of the catalog, each defined here and taken in this order: the
  northern cluster (within 6 km of 35.957 N, 117.392 W), the Garlock area (more
  than 22 km south of Trona), the 2019 zone (within ZONE_KM of a 2019 rupture
  surface trace) and the rest; the northern cluster by quarter; the burst of 2026-11-14/15;
- GrowClust depths of the northern cluster, HypoDD minus GrowClust depths;
- the HASH mechanisms on Hypoinverse locations against SCSN, and the two
  location sets against each other;
- the share of spectral fits with t* at its lower bound or fc at its upper one;
- how many of the network's picks and P polarities are by people, and how many automatic;
- the datums of the Hypoinverse start, the event without picks, the stations of the waveforms and those of
  them with picks, the types of SCSN's magnitudes, and how far the 2019 M7.1 rupture ends from the Garlock fault;
- the rate of July to October 2025 and of the rest;
- the Hypoinverse depths beyond the last bar of the histogram, the magnitude of the event that NonLinLoc and NLLoc
  place farthest apart, and seis's ML minus SCSN's magnitude below M 2 and from M 2 on.
"""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
from common import DATUM, OUT, ROOT, assert_defaults, kagan_angle, ruptures_2019, xy
from seis import source

ZONE_KM = 5.0
T_STAR_MIN = 0.001  # s, the default of seis.source.fit_spectra
assert_defaults(source.fit_spectra, t_star_min=T_STAR_MIN)
NORTH = (35.957, -117.392)
res = {
    "definitions": {
        "zone_km": ZONE_KM,
        "north_centre": NORTH,
        "north_radius_km": 6.0,
        "garlock_km_south_of_trona": 22.0,
    }
}

d = pd.read_csv(ROOT / "data/comcat.csv", parse_dates=["time"])
eq = d[d.type == "earthquake"].copy()
eq["x"], eq["y"] = xy(eq.latitude, eq.longitude)
traces = []
for _, lon, lat in ruptures_2019():
    x, y = xy(lat, lon)
    for i in range(len(x) - 1):  # densify to 100 m
        k = max(2, int(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) / 0.1))
        traces.append(
            np.c_[np.linspace(x[i], x[i + 1], k), np.linspace(y[i], y[i + 1], k)]
        )
pts = np.vstack(traces)
dist = np.array(
    [np.min(np.hypot(pts[:, 0] - a, pts[:, 1] - b)) for a, b in zip(eq.x, eq.y)]
)
nx, ny = xy(NORTH[0], NORTH[1])
north = np.hypot(eq.x - nx, eq.y - ny) <= 6.0
garlock = (eq.y < -22.0) & ~north
zone = (dist <= ZONE_KM) & ~north & ~garlock
res["sub_areas"] = {
    "events": int(len(eq)),
    "zone_2019": int(zone.sum()),
    "zone_2019_fraction": round(float(zone.mean()), 3),
    "north_cluster": int(north.sum()),
    "garlock": int(garlock.sum()),
    "elsewhere": int((~zone & ~north & ~garlock).sum()),
}
g_eq = eq[garlock]
res["garlock"] = {
    "depth_km_median": round(float(g_eq.depth.median()), 1),
    "depth_km_p5_p95": np.percentile(g_eq.depth, [5, 95]).round(1).tolist(),
    "mag_max": float(g_eq.mag.max()),
}
q = eq[north & (eq.time.dt.year == 2026)].time.dt.quarter.value_counts().sort_index()
res["north_cluster_2026_by_quarter"] = {f"Q{k}": int(v) for k, v in q.items()}
n4 = eq[north & (eq.time.dt.strftime("%Y-%m-%d") == "2026-11-04") & (eq.mag >= 2.5)]
res["north_cluster_2026_11_04_m2.5"] = [
    {"id": i, "mag": float(m)} for i, m in zip(n4.id, n4.mag)
]
b = eq[(eq.time >= "2026-11-14") & (eq.time < "2026-11-16")]
bx, by = xy(35.93, -117.71)
b = b[np.hypot(b.x - bx, b.y - by) <= 5.0]
res["burst_2026_11_14_15"] = {
    "events_within_5km_of_35.93N_117.71W": int(len(b)),
    "depth_km_min_max": [float(b.depth.min()), float(b.depth.max())],
    "mag_max": float(b.mag.max()),
}

g = pd.read_pickle(OUT / "growclust_table.pkl").set_index("event_id")
h = pd.read_pickle(OUT / "hypodd_table.pkl").set_index("event_id")
gr = g[g.relocated]  # rows GrowClust did not relocate keep their input location
gx, gy = xy(gr.latitude, gr.longitude)
gn = gr[np.hypot(gx - nx, gy - ny) <= 6.0]
gx_all, gy_all = xy(g.latitude, g.longitude)
res["north_cluster_growclust_depth_km"] = {
    "events": int(len(gn)),
    "not_relocated_within_6km": int(
        (~g.relocated & (np.hypot(gx_all - nx, gy_all - ny) <= 6.0)).sum()
    ),
    "p5_50_95": (np.percentile(gn.depth, [5, 50, 95]) / 1000).round(1).tolist(),
}
both = g[g.relocated].index.intersection(
    h[h.relocated].index
)  # as 18_relocation_figures.py
dz = (h.loc[both].depth - g.loc[both].depth) / 1000
res["hypodd_minus_growclust_depth_km"] = {
    "events": int(len(both)),
    "median": round(float(dz.median()), 3),
    "abs_median": round(float(dz.abs().median()), 3),
    "deeper_in_hypodd_by_0.5_to_1.5": int(dz.between(0.5, 1.5).sum()),
}

hg = pd.read_pickle(OUT / "hash_scsn_vs_scsn.pkl")
res["hash_growclust_vs_scsn"] = {
    "a_or_b_matches": int(hg.quality.isin(["A", "B"]).sum()),
    "a_or_b_kagan_median": round(
        float(hg.loc[hg.quality.isin(["A", "B"]), "kagan"].median()), 1
    ),
}
hj = pd.read_pickle(OUT / "hash_scsn_hypo_vs_scsn.pkl")
bq = hj[hj.quality == "B"]
res["hash_hypoinverse_vs_scsn"] = {
    "matches": int(len(hj)),
    "b_matches": int(len(bq)),
    "b_within_21deg": int((bq.kagan <= 21).sum()),
    "ci41492064": round(float(hj.loc[hj.comcat_id == "ci41492064", "kagan"].iloc[0]), 1)
    if (hj.comcat_id == "ci41492064").any()
    else None,
}
a = pd.read_pickle(OUT / "hash_scsn.pkl")
c = pd.read_pickle(OUT / "hash_scsn_hypo.pkl")
ac = a.merge(c, on="event_id", suffixes=("_g", "_h"))
k = [
    kagan_angle(
        (r.strike_1_g, r.dip_1_g, r.rake_1_g), (r.strike_1_h, r.dip_1_h, r.rake_1_h)
    )
    for r in ac.itertuples()
]
grades = ac.quality_g + ac.quality_h
res["hash_growclust_vs_hypoinverse_locations"] = {
    "events": int(len(ac)),
    "kagan_median": round(float(np.median(k)), 1),
    "grade_b_on_one_d_on_other": int(grades.isin(["BD", "DB"]).sum()),
}

f = pd.read_pickle(OUT / "source_fits.pkl")
good = f[f.status == 0]
res["spectral_fits"] = {
    "fits": int(len(f)),
    "fitted": int(len(good)),
    # within 10 % of the lower bound (a fitted value never sits exactly on it)
    "t_star_within_10pct_of_lower_bound_of_fitted": round(
        float((good.t_star <= T_STAR_MIN * 1.1).mean()), 3
    ),
    "fc_at_upper_bound_of_all": round(float((f.status == 4).mean()), 3),
}
picks = pd.read_pickle(OUT / "tables_clean" / "picks.pkl")
signs = picks[(picks.phase_hint == "P") & picks.polarity.isin(["positive", "negative"])]
res["network_picks_by_evaluation_mode"] = {
    "picks": {k: int(v) for k, v in picks.evaluation_mode.value_counts().items()},
    "p_polarities": {k: int(v) for k, v in signs.evaluation_mode.value_counts().items()},
}
shown = pd.read_pickle(OUT / "hypo_vs_scsn.pkl").depth_h / 1000  # what scripts/06_compare_locations.py gives the figure
res["hypoinverse_depths_beyond_the_histogram_km"] = [round(z, 3) for z in sorted(shown[shown > 17.5])]
mags = pd.read_pickle(OUT / "tables_clean" / "magnitudes.pkl")
scsn = mags.set_index("event_id").magnitude
scsn = scsn[~scsn.index.duplicated()]
res["magnitude_of_ci40827527"] = float(scsn[[e.endswith("=40827527") or e.endswith("ci40827527") for e in scsn.index]].iloc[0])
ml = pd.read_pickle(OUT / "source_magnitudes.pkl")
ml = ml[ml.method_id.astype(str).str.contains("seis", na=False) & (ml.magnitude_type == "ML")].set_index("event_id").magnitude
offset = pd.DataFrame({"difference": ml - scsn, "scsn": scsn}).dropna()
res["ml_minus_scsn"] = {name: {"events": int(m.sum()), "median": round(float(offset.difference[m].median()), 4)}
                        for name, m in (("below_M2", offset.scsn < 2), ("from_M2", offset.scsn >= 2))}
summer = (eq.time >= "2025-07-01") & (eq.time < "2025-11-01")
days = (pd.Timestamp("2026-12-16") - pd.Timestamp("2024-12-16")).days
res["events_per_day"] = {"all": round(len(eq) / days, 2), "july_to_october_2025": round(int(summer.sum()) / 123, 2),
                         "the_rest": round(int((~summer).sum()) / (days - 123), 2)}
datum = pd.read_pickle(OUT / "hypo_origin_table.pkl").query("preferred").depth_datum.dropna()
res["datum_m"] = {"lowest": round(float(datum.min()), 1), "median": round(float(datum.median()), 1), "highest": round(float(datum.max()), 1)}
assert abs(datum.median() - DATUM) < 1
every = pd.read_pickle(OUT / "tables_scedc" / "picks.pkl")
events = pd.read_pickle(OUT / "tables_clean" / "events.pkl").event_id
res["events_without_a_pick_in_scedc"] = [e.rsplit("=", 1)[-1] for e in events[~events.isin(every.event_id)]]
asked = set()
for path in (ROOT / "data/waveform_requests/events").glob("req_*"):
    asked |= {tuple(line.split()[:2]) for line in path.read_text().splitlines() if len(line.split()) == 6}
picked = set(zip(picks.network, picks.station))
res["waveform_stations"] = {"requested": len(asked), "with_picks": len(asked & picked), "without": sorted(".".join(s) for s in asked - picked)}
res["scsn_magnitude_types"] = {str(k): int(v) for k, v in mags.magnitude_type.value_counts().items()}
faults = [f for f in json.loads((ROOT / "data/cgs_qfaults.geojson").read_text())["features"] if "garlock" in str(f["properties"]["FLT_NAME"]).lower()]
lines = [line for f in faults for line in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "LineString" else f["geometry"]["coordinates"])]
garlock_trace = []
for line in lines:
    lon, lat = np.array(line)[:, :2].T
    x, y = xy(lat, lon)
    for i in range(len(x) - 1):
        k = max(2, int(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) / 0.1))
        garlock_trace.append(np.c_[np.linspace(x[i], x[i + 1], k), np.linspace(y[i], y[i + 1], k)])
garlock_trace = np.vstack(garlock_trace)
end = pts[pts[:, 1].argmin()]  # the southernmost point of the ruptures' surface edges, which is the M7.1's
res["rupture_end_to_garlock_km"] = round(float(np.hypot(*(garlock_trace - end).T).min()), 1)
json.dump(res, open(OUT / "report_checks.json", "w"), indent=1)
print(json.dumps(res, indent=1))
