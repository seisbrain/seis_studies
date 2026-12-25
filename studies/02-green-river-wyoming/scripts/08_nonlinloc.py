# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""NonLinLoc (seis) on the UUSS picks since 2018-08: the UUSS model hung at the surface, stations at their
elevations, structural station terms from the Hypoinverse run, and the depth PDFs."""

import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import seis.locate.nonlinloc as nll
from common import DETAIL_START, OUT, load_inventory, load_tables, picked_first, uuss_model

tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
model = uuss_model()  # top at the surface, depths below sea level
rec_ids = tables.origins[
    tables.origins.preferred & (tables.origins.time >= DETAIL_START)
].event_id.tolist()
rec = tables.select(rec_ids)
# structural part of the Hypoinverse station terms (NonLinLoc places stations at their elevations)
struct = {k: v - hyp["elev"].get(k, 0.0) for k, v in hyp["terms"].items()}
DELAYS = [(s, ph, d) for (s, ph), d in struct.items() if d]
PROJECTION = {"projection": "AZIMUTHAL_EQUIDIST WGS-84 41.6 -109.8 0.0"}
SEARCH = {  # to 14.4 km b.s.l.
    "search_grid": (
        (121, 121, 69),
        (-30000.0, -30000.0, -2600.0),
        (500.0, 500.0, 250.0),
    )
}
caught = []
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    # deeper than the search, for the waves refracted below it
    grids = nll.travel_time_grids(
        picked_first(inv, rec.picks),
        model,
        grid_spacing=250.0,
        depth_max=30000.0,
        angles=True,
        settings=PROJECTION,
    )
    KW = dict(grids=grids, delays=DELAYS, settings=SEARCH)
    runs = {
        "terms": nll.locate(rec, inv, **KW).catalog,
        "none": nll.locate(rec, inv, **KW | {"delays": []}).catalog,
    }
    # samples of the depth PDFs, with the station terms
    samples = nll.location_samples(rec, inv, **KW)
for x in w:
    caught.append((x.category.__name__, str(x.message)[:300]))

pickle.dump(
    {"runs": runs, "samples": samples, "warnings": caught},
    open(OUT / "nll.pkl", "wb"),
)
for c in sorted(set(caught)):
    print(c)
