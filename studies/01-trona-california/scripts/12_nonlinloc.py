# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""NonLinLoc (seis.locate.nonlinloc) for the M >= 1.5 events, same model and picks."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time, warnings
import numpy as np
import seis.locate.nonlinloc as nll
from seis import core
from common import OUT, hk_model, inventory, load_tables, save_tables, xy

t = load_tables("tables_clean")
inv = inventory()
model = hk_model()
mag = t.magnitudes.set_index("event_id").magnitude
ids = set(mag[mag >= 1.5].index)
sub = core.EventTables(
    events=t.events[t.events.event_id.isin(ids)],
    origins=t.origins[t.origins.event_id.isin(ids)],
    picks=t.picks[t.picks.event_id.isin(ids)],
    arrivals=t.arrivals[t.arrivals.event_id.isin(ids)],
)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = nll.locate(sub, inv, model).catalog
elapsed = time.time() - t0
print(f"nll.locate: {len(ids)} events in {time.time() - t0:.1f} s")
for x in w:
    print(type(x.message).__name__, str(x.message)[:300])
save_tables(out, "tables_nll")
o = out.origins.query("preferred").set_index("event_id")
print(o.method_id.value_counts())
# an event without picks keeps its SCSN origin: it is not located, and not compared
o = o[o.method_id.astype(str).str.contains("nonlinloc")]
h = load_tables("tables_hypo").origins.query("preferred").set_index("event_id")
s = t.origins.query("preferred").set_index("event_id")
res = {"seconds": elapsed}
for nm, ref in (("hypo", h), ("scsn", s)):
    j = o[["latitude", "longitude", "depth"]].join(
        ref[["latitude", "longitude", "depth"]], rsuffix="_r", how="inner"
    )
    x0, y0 = xy(j.latitude_r, j.longitude_r)
    x1, y1 = xy(j.latitude, j.longitude)
    dh = np.hypot(x1 - x0, y1 - y0)
    dz = (j.depth - j.depth_r) / 1000
    res[f"nll_minus_{nm}"] = {
        "n": len(j),
        "dh_km_median": float(np.median(dh)),
        "dh_km_p90": float(np.quantile(dh, 0.9)),
        "dz_km_median": float(dz.median()),
        "dz_km_mad": float((dz - dz.median()).abs().median()),
    }
res["nll_ellipse_semimajor_m_median"] = (
    float(o.max_horizontal_uncertainty.median())
    if "max_horizontal_uncertainty" in o
    else None
)
res["nll_depth_unc_m_median"] = float(o.depth_uncertainty.median())
print(json.dumps(res, indent=1))
json.dump(res, open(OUT / "nll_compare.json", "w"), indent=1)
