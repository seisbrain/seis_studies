# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Polarity statistics per event, counting each pick once.

Added after the run. 15_polarity_mechanisms.py took each pick's phase from
common.p_picks_with_phase, which joins the picks with the arrivals of every
origin. After Hypoinverse each pick has an arrival in the UUSS origin and in
the seis origin, so most picks were counted twice: polarity_per_event.csv
holds about double the polarities, and its 6-polarity threshold let in events
with 3 to 5. HASH is not affected (it reads the preferred origin's arrivals).
This script repeats the statistics with one row per pick, the phase taken from
the preferred origin's arrival, and writes results/polarity_unique.json and
results/polarity_per_event_unique.csv.
"""

import json
import pickle
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import pandas as pd
from common import OUT, load_tables

tables, cid = load_tables()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
pol = pd.read_pickle(OUT / "polarity_wf.pkl")
DEC = ["positive", "negative"]

pref = cat.origins[cat.origins.preferred]
arr = cat.arrivals[cat.arrivals.origin_id.isin(pref.resource_id)][["pick_id", "phase"]]
assert arr.pick_id.is_unique, "one preferred-origin arrival per pick"
picks = cat.picks.merge(arr.rename(columns={"pick_id": "resource_id"}), on="resource_id", how="left", validate="one_to_one")
assert picks.resource_id.is_unique
picks["phase_hint"] = picks["phase_hint"].where(picks["phase_hint"] != "", picks["phase"].fillna(""))
seis_pol = picks.resource_id.map(pol.set_index("resource_id").polarity)
picks["polarity"] = picks.polarity.where(picks.polarity.isin(DEC), seis_pol.where(seis_pol.isin(DEC), picks.polarity))

pp = picks[picks.phase_hint == "P"]
g = pp.groupby("event_id").polarity.value_counts().unstack(fill_value=0).reindex(columns=DEC, fill_value=0)
g["n"] = g.positive + g.negative
g = g[g.n > 0]
g["fneg"] = g.negative / g.n
o = pref.set_index("event_id")
g = g.join(o[["latitude", "longitude"]])
g["comcat_id"] = g.index.map(cid)
uu = tables.origins[tables.origins.preferred].set_index("event_id")
g["uu_depth"] = uu.depth.reindex(g.index)
la = g.latitude.between(41.53, 41.60) & g.longitude.between(-109.93, -109.83)
g["group"] = np.where(g.comcat_id.isin(["uu50109970", "uu50194715"]), "1995/2000 collapses",
                      np.where(g.uu_depth > 10000, "deep in ComCat (>10 km)", np.where(la, "Little America cluster", "other district events")))
g.to_csv(OUT / "polarity_per_event_unique.csv")

res = {"decided_p_polarities": int(g.n.sum()), "events_n_ge_6": int((g.n >= 6).sum()), "groups": {}}
for grp, x in g[g.n >= 6].groupby("group"):
    res["groups"][grp] = {"events": int(len(x)), "fneg_median": round(float(x.fneg.median()), 2),
                          "all_negative": int((x.fneg == 1).sum()), "fneg_ge_0.8": int((x.fneg >= 0.8).sum()),
                          "compressions_ge_30pct": int((x.fneg <= 0.7).sum()), "polarities_median": float(x.n.median())}
res["collapses"] = {r.comcat_id: {"up": int(r.positive), "down": int(r.negative)} for r in g[g.group == "1995/2000 collapses"].itertuples()}
(OUT / "polarity_unique.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
