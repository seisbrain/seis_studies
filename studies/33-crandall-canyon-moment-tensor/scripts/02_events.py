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
            best = tensors(event, stations, spool, store, mode=mode, errors=True)
            solutions.append(best.assign(**key))
            said[f"{event_id}, {mode}, {100 * change:+g} %"] = best.attrs["warnings"]
        if change == 0:
            draws = np.random.default_rng(0)
            for n in range(HALVES):
                chosen = stations.loc[np.sort(draws.permutation(len(stations))[: len(stations) // 2])]
                row = tensors(event, stations, spool, store, station_settings=chosen[["network", "station"]])
                halves.append(row.assign(draw=n))
    # As a user runs it: no options but the mode, the depth of the catalog, and each station's ground as the model's
    # top. The network has the collapse 2.5 km above the sea, and the earthquake 6.85 km below it.
    own = catalog(event_id, depth={"collapse": -2500.0, "earthquake": 6850.0}[event_id])
    for mode in ("deviatoric", "full"):  # the default first
        try:
            row = tensors(own, stations, spool, None, None, mode, errors=True, model=MODEL, settings={})
            defaults.append(row.assign(mode=mode))
            said[f"{event_id}, no options, {mode}"] = row.attrs["warnings"]
        except ValueError as error:
            said[f"{event_id}, no options, {mode}"] = [f"ValueError: {error}"]

pd.concat(by_depth).to_csv(OUT / "by_depth.csv", index=False)
pd.concat(solutions).to_csv(OUT / "solutions.csv", index=False)
pd.concat(halves).to_csv(OUT / "halves.csv", index=False)
(OUT / "defaults.csv").unlink(missing_ok=True)  # no old one, should seis refuse these runs: warnings.json says why
if defaults:
    pd.concat(defaults).to_csv(OUT / "defaults.csv", index=False)
(OUT / "warnings.json").write_text(json.dumps(said, indent=2) + "\n")
