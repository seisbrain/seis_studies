# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The two events. With the paper's recipe at each depth, in three models and with less freedom for the
tensor; with half of the stations; and as a user runs it who leaves the options out."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
from case import DEPTHS, EVENTS, MODEL, OUT  # noqa: E402
from invert import catalog, green, tensors  # noqa: E402

CHANGES = [0.0, -0.05, 0.05]  # all velocities of the paper's model changed by this share
HALVES = 100
OUT.mkdir(exist_ok=True)

by_depth, solutions, halves, defaults, said = [], [], [], [], {}
for event_id in EVENTS.index:
    stations, velocity, after = records.load(event_id)
    start = EVENTS.loc[event_id, "time"] + pd.Timedelta(seconds=after[0])
    spool = records.spool(stations, velocity, start)
    event = catalog(event_id)
    for change in CHANGES:
        store = green(event_id, stations, change)
        for mode in ("full", "deviatoric"):
            key = {"model": change, "mode": mode}
            for depth in DEPTHS:
                row = tensors(event, stations, spool, store, [depth], mode)
                by_depth.append(row.assign(**key))
            best = tensors(event, stations, spool, store, mode=mode, comments=True)
            solutions.append(best.assign(**key))
            said[f"{event_id}, {mode}, {100 * change:+g} %"] = best.attrs["warnings"]
        if change == 0:
            draws = np.random.default_rng(0)
            for n in range(HALVES):
                chosen = stations.loc[np.sort(draws.permutation(len(stations))[: len(stations) // 2])]
                row = tensors(event, stations, spool, store, station_settings=chosen[["network", "station"]])
                halves.append(row.assign(draw=n))
    # As a user runs it: no options but the mode, the depth of the catalog, and each station's ground as the model's
    # top. The network has the collapse 2.5 km above the sea, higher than the lowest station: seis skips it and asks for
    # trial depths. It then gets those of the default ones, up to 5 km above and below, that are below the ground.
    own = catalog(event_id, depth={"collapse": -2500.0, "earthquake": 6850.0}[event_id])
    usual = own.origins["depth"].iloc[0] + np.arange(-5000.0, 5001.0, 1000.0)
    for mode in ("deviatoric", "full"):  # the default first
        row = tensors(own, stations, spool, None, None, mode, comments=True, model=MODEL, settings={})
        said[f"{event_id}, no options, {mode}"] = row.attrs["warnings"]
        if row.empty:
            below = usual[usual > -stations["elevation"].min()].tolist()
            row = tensors(own, stations, spool, None, below, mode, comments=True, model=MODEL, settings={})
            said[f"{event_id}, trial depths below the ground, {mode}"] = row.attrs["warnings"]
        defaults.append(row.assign(mode=mode))

pd.concat(by_depth).to_csv(OUT / "by_depth.csv", index=False)
pd.concat(solutions).to_csv(OUT / "solutions.csv", index=False)
pd.concat(halves).to_csv(OUT / "halves.csv", index=False)
pd.concat(defaults).to_csv(OUT / "defaults.csv", index=False)
(OUT / "warnings.json").write_text(json.dumps(said, indent=2) + "\n")
