# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate the 60 events that no model was made from, with Hypoinverse and NonLinLoc.

With, for each earth, draw and first model (`with`):

    first            the first model
    first+delays     the first model, and the delays found with its velocities held
    inverted         the inverted model
    inverted+delays  the inverted model and its delays
    mean             the true mean model
    3d               the true 3D earth (NonLinLoc only)

Writes results/locations.parquet, one row for each event, draw and run (kept with the run, not committed).
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
events = pd.read_csv(STUDY / "results" / "events.csv")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
draws = range(1, case.DRAWS + 1)
key = ["earth", "draw", "first", "run"]
found = pd.read_csv(STUDY / "results" / "models.csv").set_index(key).sort_index()
late = pd.read_csv(STUDY / "results" / "delays.csv").set_index(key).sort_index()
results = []

for earth in ("layers", "3d"):
    picks = {d: running.tables(running.read_picks(earth, d), events.event[events.use == "judged"]) for d in draws}
    for program in ("hypoinverse", "nonlinloc"):
        def run(model, draw, first, what, delays=None):
            out = running.locate_with(program, picks[draw], stations, model, delays)
            results.append(out.assign(program=program, earth=earth, draw=draw, first=first, **{"with": what}))

        began = time.time()
        fixed = {"mean": running.input_of(program, stations, running.layers(*case.mean_by_depth()))}
        if program == "nonlinloc" and earth == "3d":
            fixed["3d"] = running.nll.travel_time_grids(stations, running.true_grid())
        for what, model in fixed.items():
            for d in draws:
                run(model, d, "none", what)
        for name, (_, vp, vs) in case.first_models().items():
            first = running.input_of(program, stations, running.layers(vp, vs))
            for d in draws:
                run(first, d, name, "first")
                run(first, d, name, "first+delays", late.loc[(earth, d, name, "held")])
                m = found.loc[(earth, d, name, "default")]
                model = running.input_of(program, stations, running.layers(m.vp.to_numpy(), m.vs.to_numpy()))
                run(model, d, name, "inverted")
                run(model, d, name, "inverted+delays", late.loc[(earth, d, name, "default")])
        print(f"{earth} {program}: {time.time() - began:.0f} s", flush=True)

table = errors(pd.concat(results, ignore_index=True), events, case.to_xy)
table.merge(events[["event", "group"]], on="event").to_parquet(STUDY / "results" / "locations.parquet", index=False)
