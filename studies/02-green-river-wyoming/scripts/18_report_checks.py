# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Numbers of the report that no earlier script wrote out.

Added after the run, so every number on the page comes from a committed script.
It reads results of 13_source.py and 15_polarity_mechanisms.py and writes
results/report_checks.json:

- spectral Mw against UUSS ML, per fit (13_source.py only compared with seis ML);
- how many of the HASH mechanisms (gaps 180/90 deg) have an azimuthal gap
  within HASH's default of 90 deg. The takeoff gaps were not kept, so this is an
  upper bound on the events the default gaps (90/60 deg) would accept;
- median residual per station and phase before station terms (elevation delays
  only, depth fixed, events since DETAIL_START, at least 5 picks);
- the RMS of the deep ComCat events at the trona level (480 m) and at 12 km in
  the fixed-depth scan of 07_hypoinverse.py (with station terms);
- the NonLinLoc run without station terms (08_nonlinloc.py);
- GrowClust events above the model top, and where HypoDD and GrowClust put the
  Little America cluster (14_relocation.py).
"""

import json
import pickle
import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import pandas as pd
from common import DATA, DETAIL_START, OUT, km_xy, load_tables, uuss_model

src = pickle.load(open(OUT / "source.pkl", "rb"))
ml = pd.read_csv(OUT / "ml_seis.csv", index_col="event_id")
res = {"mw_minus_uu_ml": {}}
for name, p in src["params"].items():
    d = (p.mw - ml.uu_ml.reindex(p.index)).dropna()
    res["mw_minus_uu_ml"][name] = {
        "n": int(len(d)),
        "median": round(float(d.median()), 2),
        "std": round(float(d.std()), 2),
    }
h = pickle.load(open(OUT / "polarity_mechanisms.pkl", "rb"))["hash"]
res["hash_default_gaps"] = {
    "mechanisms": int(len(h)),
    "azimuthal_gap_le_90": int((h.azimuthal_gap <= 90).sum()),
    "azimuthal_gap_median": round(float(h.azimuthal_gap.median()), 0),
}

hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_elev"]
pref = cat.origins[cat.origins.preferred]
arr = cat.arrivals[cat.arrivals.origin_id.isin(pref.resource_id)]
arr = arr.assign(station=arr.pick_id.map(cat.picks.set_index("resource_id").station))
arr = arr[
    arr.origin_id.map(pref.set_index("resource_id").time) >= pd.Timestamp(DETAIL_START)
]
per = arr.groupby(["station", "phase"]).agg(
    n=("time_residual", "size"),
    residual_s=("time_residual", "median"),
    distance_deg=("distance", "median"),
)
per = per[per.n >= 5].round(2).sort_values("distance_deg")
res["residuals_elevation_delays_only"] = [
    {"station": st, "phase": ph, **row}
    for (st, ph), row in per.to_dict("index").items()
]
scan = pd.DataFrame({z: s.standard_error for z, s in hyp["scan"]["terms"].items()})
deep = {
    d["id"]: d["time"][:10]
    for d in json.loads((OUT / "catalog_summary.json").read_text())[
        "deep_events_gt10km"
    ]
}
rows = {}
for event_id in scan.index:
    comcat_id = "uu" + event_id.rsplit("/", 1)[-1]
    if comcat_id in deep and scan.loc[event_id, [480.0, 12000.0]].notna().all():
        rows[comcat_id] = {
            "date": deep[comcat_id],
            "rms_480m": round(float(scan.loc[event_id, 480.0]), 3),
            "rms_12km": round(float(scan.loc[event_id, 12000.0]), 3),
            "lower_at_12km": round(
                float(scan.loc[event_id, 480.0] - scan.loc[event_id, 12000.0]), 3
            ),
        }
res["deep_events_depth_scan"] = dict(sorted(rows.items(), key=lambda kv: kv[1]["date"]))

nll = pickle.load(open(OUT / "nll.pkl", "rb"))["runs"]
res["nonlinloc"] = {}
located = {}
for name, run in nll.items():
    # as 09_location_figures.py: events NonLinLoc did not locate keep their
    # input origin as preferred, so take only NonLinLoc's own origins
    pref = run.origins[run.origins.preferred]
    origin = pref[pref.method_id.astype(str).str.contains("nonlinloc")].set_index(
        "event_id"
    )
    located[name] = origin
    res["nonlinloc"][name] = {
        "events": int(len(origin)),
        "not_located": int(len(pref) - len(origin)),
        "depth_m_bsl_median": round(float(origin.depth.median()), 0),
        "rms_s_median": round(float(origin.standard_error.median()), 3),
    }
both = sorted(set.intersection(*(set(o.index) for o in located.values())))
res["nonlinloc_located_in_every_run"] = {
    "events": len(both),
    **{
        name: {
            "depth_m_bsl_median": round(float(o.loc[both].depth.median()), 0),
            "rms_s_median": round(float(o.loc[both].standard_error.median()), 3),
        }
        for name, o in located.items()
    },
}

# The catalog and its products (01_download_catalog.sh)
wide = pd.read_csv(DATA / "comcat_look" / "wide.csv")
details = sorted((DATA / "comcat" / "detail").glob("*.geojson"))
sources = {"uu": 0, "us": 0}
tensors, texts = [], {}
for f in details:
    products = json.load(open(f))["properties"]["products"]
    for p in products.get("impact-text", []):
        texts[f.stem] = p["contents"][""]["bytes"].strip()
    for src in sources:
        sources[src] += any(
            p.get("source") == src for p in products.get("phase-data", [])
        )
    tensors += [
        f.stem + " " + p.get("source", "") for p in products.get("moment-tensor", [])
    ]
res["catalog_products"] = {
    "wide_box_events": int(len(wide)),
    "box_details": len(details),
    "events_with_phase_data": sources,
    "moment_tensors": tensors,
    "impact_texts": texts,
}
tables, _ = load_tables()
res["uuss_products"] = {
    "picks_with_a_phase_hint": int((tables.picks.phase_hint.fillna("") != "").sum()),
    "amplitudes": int(len(tables.amplitudes)),
    "magnitude_types": tables.magnitudes.magnitude_type.value_counts().to_dict(),
}

top = float(uuss_model().to_frame().depth_min[0])  # model top, m below sea level
start = hyp["catalogs"]["fixed_terms"].origins
start = start[start.preferred].set_index("event_id")
reloc = pickle.load(open(OUT / "relocation.pkl", "rb"))["results"]
grow = reloc["growclust"]
above = grow[grow.depth < top]
res["growclust_above_model_top"] = {
    "model_top_m_bsl": top,
    "events": int(len(above)),
    "most_above_m": round(float(top - above.depth.min()), 0) if len(above) else 0.0,
}
la_ids = start[
    start.latitude.between(41.53, 41.60) & start.longitude.between(-109.93, -109.83)
].index
la = {k: v[v.index.isin(la_ids)] for k, v in reloc.items()}
both = la["growclust"].index.intersection(la["hypodd"].index)
xg, _ = km_xy(la["growclust"].loc[both].latitude, la["growclust"].loc[both].longitude)
xh, _ = km_xy(la["hypodd"].loc[both].latitude, la["hypodd"].loc[both].longitude)
_, yh = km_xy(la["hypodd"].latitude, la["hypodd"].longitude)
res["little_america"] = {
    "hypodd_events": int(len(la["hypodd"])),
    "hypodd_longitude_median": round(float(la["hypodd"].longitude.median()), 4),
    "hypodd_north_south_p5_p95_km": round(
        float(np.subtract(*np.percentile(yh, [95, 5]))), 2
    ),
    "events_in_both": int(len(both)),
    "growclust_east_of_hypodd_km_median": round(float(np.median(xg - xh)), 2),
}
(OUT / "report_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
