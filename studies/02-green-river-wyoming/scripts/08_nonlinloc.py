# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""NonLinLoc (seis) on the UUSS picks since 2018-08: the UUSS model hung at the surface, stations at their
elevations, structural station terms from the Hypoinverse run, and the depth PDFs."""

import pickle
import sys
import time
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import seis.locate.nonlinloc as nll
from common import DETAIL_START, OUT, load_inventory, load_tables, uuss_model
from seis import core
from seis.core import grid, proj, tables as ctables, times

tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
P = proj.Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 41.6 -109.8 0.0")
DATUM = 1990.0
model = uuss_model(datum=DATUM)  # top at the surface, depths below sea level
rec_ids = tables.origins[
    tables.origins.preferred & (tables.origins.time >= DETAIL_START)
].event_id.tolist()
rec = tables.select(rec_ids)
# structural part of the Hypoinverse station terms (NonLinLoc places stations at their elevations)
struct = {k: v - hyp["elev"].get(k, 0.0) for k, v in hyp["terms"].items()}
# The catalog interface takes station codes. Only the array layer uses grid labels.
CODES = [(s, ph, d) for (s, ph), d in struct.items() if d]
labels = core.channel_table(inv).drop_duplicates(["network", "station", "location"])
labels = {
    s: [grid.station_label(r.network, r.station, r.location) for r in g.itertuples()]
    for s, g in labels.groupby("station")
}
DELAYS = [(lab, ph, d) for s, ph, d in CODES for lab in labels.get(s, [])]
SEARCH = (
    (121, 121, 69),
    (-30000.0, -30000.0, -2600.0),
    (500.0, 500.0, 250.0),
)  # to 14.4 km b.s.l.
caught = []
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    grids = nll.travel_time_angle_grids(
        inv, model, projection=P, grid_spacing=250.0, max_depth=30000.0
    )
    tgrid = time.time() - t0
    runs = {}
    for name, dl in (("terms", CODES), ("none", [])):
        t1 = time.time()
        runs[name] = nll.locate(rec, inv, grids=grids, search_grid=SEARCH, delays=dl)
        print(name, f"{time.time() - t1:.1f} s")
for x in w:
    caught.append((x.category.__name__, str(x.message)[:300]))
print(f"grids {len(grids)} in {tgrid:.1f} s")

# pdf samples with locate_arrays, as in the NonLinLoc guide
picks = rec.picks.merge(
    rec.arrivals[["pick_id", "phase"]].rename(columns={"pick_id": "resource_id"}),
    how="left",
)
picks["phase_hint"] = picks["phase_hint"].where(
    picks["phase_hint"] != "", picks["phase"]
)
ids = rec.events["event_id"]
picks = picks.set_index("event_id").loc[ids].reset_index()
n = picks.groupby("event_id", sort=False).size()[ids].to_numpy()
arrays = nll.locate_arrays(
    [grid.station_label(*c) for c in zip(picks.network, picks.station, picks.location)],
    picks["phase_hint"].tolist(),
    times.epoch_seconds(picks["time"]),
    picks["uncertainty"].fillna(0.05).to_numpy(),
    np.concatenate([[0], np.cumsum(n)]),
    grids,
    SEARCH,
    projection=P,
    random_stream=ctables.stream_ids(rec),
    keep_scatter=True,
    delays=DELAYS,
)
off = (
    np.concatenate([[0], np.cumsum(arrays["n_scatter"])])
    if "n_scatter" in arrays
    else None
)
pickle.dump(
    {"runs": runs, "arrays": arrays, "event_ids": ids.tolist(), "warnings": caught},
    open(OUT / "nll.pkl", "wb"),
)
print(sorted(arrays.keys()))
for c in sorted(set(caught)):
    print(c)
