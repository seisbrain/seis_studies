# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: events at known places, and the first P and S times at every station, with the panel
and without it (rays.py).

Writes results/{events,travel_times}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import rays  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]


def places(where, n, rng):
    kind, *size = where
    if kind == "panel":  # over or under it, up to so far from the middle along x and y
        return rng.uniform(-size[0], size[0], (n, 2))
    if kind == "place":  # around it
        turn, far = rng.uniform(0, 2 * np.pi, n), size[2] * np.sqrt(rng.uniform(0, 1, n))
        return np.array(size[:2]) + np.c_[far * np.cos(turn), far * np.sin(turn)]
    # beside the edge: a place along one of the four sides, and so far outside
    side, along, out = rng.permutation(np.arange(n) % 4), rng.uniform(-1, 1, n), rng.uniform(*size, n)
    x, y = case.PANEL["half_x"], case.PANEL["half_y"]
    sides = [np.c_[along * x, -y - out], np.c_[x + out, along * y], np.c_[along * x, y + out], np.c_[-x - out, along * y]]
    return np.choose(side[:, None], sides)


rng = np.random.default_rng([case.SEED, 1])
rows = []
for use in ("judged", "delays"):
    for group, g in case.GROUPS.items():
        n = g["n" if use == "judged" else "delays"]
        low, high = g["depth"]
        depth = rng.permutation(low + (high - low) * (np.arange(n) + rng.uniform(0, 1, n)) / n)
        rows.append(pd.DataFrame(places(g["where"], n, rng), columns=["x", "y"]).assign(depth=depth, group=group, use=use))
events = pd.concat(rows, ignore_index=True).round({"x": 1, "y": 1, "depth": 1})
events.insert(0, "event", [f"e{i:03d}" for i in range(len(events))])
events["time"] = pd.Timestamp("2030-01-01") + pd.to_timedelta(3600.0 * np.arange(len(events)), unit="s")
events["latitude"], events["longitude"] = case.to_latlon(events.x, events.y)

# Straight up through the panel no wave goes: the time is that of a place 1 cm to the side
for wave in "PS":
    up, beside = (rays.first_times(case.LAYERS, wave, [[0.0, 0.0, 563.0]], [[x, 0.0, 0.0]], case.PANEL) for x in (0.0, 0.01))
    assert up[1][0, 0] == "round" and abs(up[0][0, 0] - beside[0][0, 0]) < 1e-5

at, stations = events[["x", "y", "depth"]].to_numpy(), case.STATIONS[["x", "y", "depth"]].to_numpy()
times = []
for truth, panel in (("panel", case.PANEL), ("solid", None)):
    for wave in "PS":
        t, way = rays.first_times(case.LAYERS, wave, at, stations, panel)
        if panel:  # half the spacing of the points on the edges must change nothing that matters
            finer, _ = rays.first_times(case.LAYERS, wave, at, stations, panel, step=rays.STEP / 2)
            assert np.abs(finer - t).max() < 1e-4
        times.append(pd.DataFrame(dict(
            truth=truth, event=np.repeat(events.event, len(stations)), station=np.tile(case.STATIONS.station, len(at)),
            phase=wave, travel_time=t.ravel(), way=way.ravel())))
times = pd.concat(times, ignore_index=True)
events.to_csv(STUDY / "results" / "events.csv", index=False)
times.round({"travel_time": 7}).to_csv(STUDY / "results" / "travel_times.csv", index=False)

both = times.pivot(index=["event", "station", "phase"], columns="truth", values="travel_time").reset_index()
both["late"] = 1e3 * (both.panel - both.solid)
both = both.merge(events[["event", "group", "use"]], on="event").query("use == 'judged'")
print(both.groupby(["group", "phase", "station"], sort=False).late.median().unstack().round(1).to_string())
