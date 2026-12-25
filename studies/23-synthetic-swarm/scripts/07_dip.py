# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Why the main fault comes out too flat: the detection of each draw, relocated as the guide shows with
the same correlation times, but with other velocities or from other starts.

    as the guide shows      the user's velocities, from the located events: detection_dd of 04_catalogs.py
    true velocities         those of the rock
    starts moved up         every event by as much as the located ones are too deep in the median
    both                    the last two
    also located with them  the true velocities for Hypoinverse too, which located the known events; each new
                            event starts at the place of one of these
    velocities 5 % higher, 5 % lower, Vp/Vs 1.68, 1.78
                            what a user can try, by the guide of HypoDD ("Read the results"), to see what
                            an error of the velocity model does

Writes results/dip.csv, one row for each draw and run: the events that HypoDD moves, the plane that
`seis.catalog.fault_planes` finds for the main fault, how far (degrees) it is off, by how much (m) the starts
are too deep in the median, and how far down (m) HypoDD moves the group.
"""

import pickle
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import truth  # noqa: E402
import workflow as w  # noqa: E402

INVENTORY = seis.read_inventory(str(case.WORK / "stations.xml"))
USER, TRUE = w.user_model(case.USER_LAYERS, case.USER_VP_VS), seis.LayeredModel(**case.TRUE_MODEL)
TRIED = {f"velocities 5 % {name}": w.user_model(case.USER_LAYERS.assign(vp=case.USER_LAYERS.vp * factor), case.USER_VP_VS)
         for name, factor in (("higher", 1.05), ("lower", 0.95))}
TRIED |= {f"Vp/Vs {ratio}": w.user_model(case.USER_LAYERS, ratio) for ratio in (1.68, 1.78)}
PLACE = ["latitude", "longitude", "depth"]


def too_deep(catalog, true):
    c = truth.matched(w.rows(catalog), true)
    return truth.places(c[c.true >= 0], true).depth_error.median()


def located_again(catalog, model):
    """The catalog with the known events located again, with this model, and the new ones at their places."""
    old = catalog.origins[catalog.origins["method_id"].str.contains("hypoinverse")].set_index("event_id")[PLACE]
    new = w.hypo.locate(catalog.select(old.index.tolist()), INVENTORY, model).catalog.origins.query("preferred")
    of = catalog.origins[PLACE].merge(old.join(new.set_index("event_id")[PLACE].add_suffix("_new")), on=PLACE, how="left")
    if of["depth_new"].notna().sum() != len(catalog.events):
        raise RuntimeError("an event is at the place of no known one")
    return catalog.replace(origins=catalog.origins.assign(**{k: of[f"{k}_new"].fillna(of[k]).to_numpy() for k in PLACE}))


rows = []
for draw in range(1, case.DRAWS + 1):
    true = truth.truth(draw)
    located, times = pickle.loads((case.WORK / "catalogs" / f"{draw:02d}.pkl").read_bytes())
    raised = located.replace(origins=located.origins.assign(depth=located.origins["depth"] - too_deep(located, true)))
    runs = {"as the guide shows": (located, USER), "true velocities": (located, TRUE), "starts moved up": (raised, USER),
            "both": (raised, TRUE), "also located with them": (located_again(located, TRUE), TRUE)}
    runs |= {name: (located, model) for name, model in TRIED.items()}
    for name, (start, model) in runs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (of events that stay where they are, and of planes that are left out)
            c = truth.moved(truth.matched(w.rows(w.relocated(start, times, INVENTORY, model)), true))
            main = max((f for f in truth.faults(c, true) if f["plane"] == "main"), key=lambda f: f["events"], default={})
        rows.append({"draw": draw, "run": name, "moved": len(c)} | {k: main.get(k) for k in ("events", "strike", "dip", "angle")}
                    | {"starts_too_deep": round(too_deep(start, true), 1) + 0.0, "moved_down": round(truth.moved_down(c, w.rows(start)), 1)})
table = pd.DataFrame(rows).round(2)
table.to_csv(case.STUDY / "results" / "dip.csv", index=False)
print(table.to_string())
print(table.groupby("run", sort=False)[["dip", "angle"]].agg(["mean", "min", "max"]).round(1).to_string())
