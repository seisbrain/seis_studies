# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Polarity statistics per event (UUSS analyst polarities, completed by seis.pick.polarity where UUSS has none), HASH
on them, the 1995 and 2000 collapses with relaxed gap limits, and a figure.

Corrected and rerun after the first run, on the same machine and environment:
the first run took each pick's phase from common.p_picks_with_phase, which
joins the arrivals of every origin. After Hypoinverse each pick has an arrival
in the UUSS origin and in the seis origin, so the per-event statistics, the
ray statistics and the left panel of the figure counted most picks twice.
Each pick now takes its phase from the preferred origin's arrival, once.
HASH was not affected (EventTables keeps one of each repeated pick); its
results are unchanged by the rerun."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)

import numpy as np
import pandas as pd
import seis.source.hash as hash
from common import plot_data, OUT, load_inventory, load_tables, uuss_model
from seis import core

tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
pol = pd.read_pickle(OUT / "polarity_wf.pkl")
model = uuss_model(datum=1990.0)
DEC = ["positive", "negative"]

# merged polarity: UUSS where decided, else seis (waveform) where decided
pw = pol.set_index("resource_id")
pref = cat.origins[cat.origins.preferred]
parr = cat.arrivals[cat.arrivals.origin_id.isin(pref.resource_id)][["pick_id", "phase"]]
assert parr.pick_id.is_unique, "one preferred-origin arrival per pick"
picks = cat.picks.merge(
    parr.rename(columns={"pick_id": "resource_id"}),
    on="resource_id",
    how="left",
    validate="one_to_one",
)
picks["phase_hint"] = picks["phase_hint"].where(
    picks["phase_hint"] != "", picks["phase"].fillna("")
)
picks = picks.drop(columns="phase")
seis_pol = picks.resource_id.map(pw.polarity)
merged = picks.polarity.where(
    picks.polarity.isin(DEC), seis_pol.where(seis_pol.isin(DEC), picks.polarity)
)
picks = picks.assign(polarity=merged)
d = cat.as_dict()
d["picks"] = picks
cat_m = core.EventTables(**d)

o = cat_m.origins[cat_m.origins.preferred].set_index("event_id")
pp = picks[picks.phase_hint == "P"]
g = (
    pp.groupby("event_id")
    .polarity.value_counts()
    .unstack(fill_value=0)
    .reindex(columns=DEC, fill_value=0)
)
g["n"] = g.positive + g.negative
g["fneg"] = g.negative / g.n
g = g[g.n > 0]
g = g.join(o[["time", "latitude", "longitude"]])
g["comcat_id"] = g.index.map(cid)
uu = tables.origins[tables.origins.preferred].set_index("event_id")
g["uu_depth"] = uu.depth.reindex(g.index)
la = g.latitude.between(41.53, 41.60) & g.longitude.between(-109.93, -109.83)
g["group"] = np.where(
    g.comcat_id.isin(["uu50109970", "uu50194715"]),
    "1995/2000 collapses",
    np.where(
        g.uu_depth > 10000,
        "deep in ComCat (>10 km)",
        np.where(la, "Little America cluster", "other district events"),
    ),
)
g.to_csv(OUT / "polarity_per_event.csv")
# Decided polarities that are not counted: picks with no phase (no hint and no
# preferred-origin arrival) and decided S picks
decided = picks.polarity.isin(DEC)
summ = {
    "decided_p_polarities": int(g.n.sum()),
    "events_n_ge_6": int((g.n >= 6).sum()),
    "decided_not_counted": {
        "no_phase": int((decided & (picks.phase_hint == "")).sum()),
        "not_p": int((decided & ~picks.phase_hint.isin(["P", ""])).sum()),
    },
    # the groups: the two collapses by ComCat id; ComCat depth > 10 km; the
    # Little America box (41.53-41.60 N, 109.93-109.83 W, seis locations,
    # any year: wider than the 2024-26 sequence of 05_catalog_summary.py);
    # the other events
    "groups": {},
}
for grp, x in g[g.n >= 6].groupby("group"):
    summ["groups"][grp] = {
        "events": int(len(x)),
        "fneg_median": round(float(x.fneg.median()), 2),
        "all_negative": int((x.fneg == 1).sum()),
        "fneg_ge_0.8": int((x.fneg >= 0.8).sum()),
        "with_a_compression": int((x.positive > 0).sum()),
        "compressions_ge_30pct": int((x.fneg <= 0.7).sum()),
        "polarities_median": float(x.n.median()),
        "before_2024_11": int((x.time < "2024-11-01").sum()),
    }
summ["collapses"] = {
    r.comcat_id: {"up": int(r.positive), "down": int(r.negative)}
    for r in g[g.group == "1995/2000 collapses"].itertuples()
}

# HASH: merged polarities, relaxed limits for the sparse network
KW = dict(
    max_azimuthal_gap=180.0,
    max_takeoff_gap=90.0,
    max_distance=300000.0,
    min_observations=6,
)
caught = []
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = hash.focal_mechanisms(cat_m, inv, model, **KW)
    inp = hash.focal_mechanism_inputs(cat_m, inv, model, max_distance=300000.0)
caught += [(x.category.__name__, str(x.message)[:300]) for x in w]
fm = core.to_tables(res).focal_mechanisms
fm = fm[fm.preferred].set_index("event_id")
fm = fm.join(g[["fneg", "n", "group"]])
summ["hash"] = {
    "mechanisms": int(len(fm)),
    "quality": fm.quality.value_counts().to_dict(),
    "p_plunge_median": round(float(fm.p_plunge.median()), 1),
    "p_plunge_ge_45": int((fm.p_plunge >= 45).sum()),
    "misfit_median": round(float(fm.misfit.median()), 2),
    "by_group_p_plunge_median": fm.groupby("group")
    .p_plunge.median()
    .round(1)
    .to_dict(),
}
# focal_mechanism_inputs gives distances and azimuths but no takeoff angles: take them from the located arrivals
arr = cat_m.arrivals[
    cat_m.arrivals.origin_id.isin(cat_m.origins[cat_m.origins.preferred].resource_id)
]
arr = arr.drop(columns=["event_id"], errors="ignore").merge(
    pp[["resource_id", "event_id", "polarity"]].rename(
        columns={"resource_id": "pick_id"}
    ),
    on="pick_id",
)
arr = arr[arr.polarity.isin(DEC)]
dist = np.asarray(inp["distance"])
summ["rays"] = {
    "distance_km_p5_50_95": (np.percentile(dist, [5, 50, 95]) / 1000).round(0).tolist(),
    "takeoff_deg_p5_50_95": np.percentile(arr.takeoff_angle.dropna(), [5, 50, 95])
    .round(0)
    .tolist(),
}
# collapses with relaxed gaps
col = [e for e, c in cid.items() if c in ("uu50109970", "uu50194715")]
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rc = hash.focal_mechanisms(
        cat_m.select(col),
        inv,
        model,
        max_azimuthal_gap=300.0,
        max_takeoff_gap=90.0,
        max_distance=450000.0,
        min_observations=6,
    )
caught += [(x.category.__name__, str(x.message)[:300]) for x in w]
fc = core.to_tables(rc).focal_mechanisms
fc = fc[fc.preferred]
summ["collapses_relaxed"] = [
    {
        "comcat_id": cid[r.event_id],
        "strike": round(r.strike_1),
        "dip": round(r.dip_1),
        "rake": round(r.rake_1),
        "p_plunge": round(r.p_plunge),
        "quality": r.quality,
        "misfit": round(r.misfit, 2),
        "n": r.station_polarity_count,
    }
    for r in fc.itertuples()
]
summ["warnings"] = sorted(set(caught))
pickle.dump(
    {"per_event": g, "hash": fm, "collapses": fc},
    open(OUT / "polarity_mechanisms.pkl", "wb"),
)
(OUT / "polarity_mechanisms.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))


e2 = arr[arr.event_id == col[1]]
plot_data(
    "polarities_mechanisms",
    counts=g[g.n >= 3][["group", "n", "fneg"]].values,
    rays=e2[["azimuth", "takeoff_angle", "polarity"]].values,
    mechanisms=fm[["group", "p_plunge"]].values,
)
