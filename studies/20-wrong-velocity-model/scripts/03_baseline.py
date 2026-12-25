# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline that must work: the right model and picks without errors give the truth.

NonLinLoc gets the 3D structure itself. Both programs get flat ground and the rock alone, whose
velocity depends on depth only, in layers of 500 m. If an event under or near the network is
farther off than LIMIT, or their median than MEDIAN, something in the study is wrong: it stops.
What is left of an error is taken apart on the flat rock: thinner layers for Hypoinverse; for
NonLinLoc a finer grid of travel times, and then also (almost) no model error in its likelihood.
Writes results/baseline.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import locating  # noqa: E402
import seis  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
MEDIAN, LIMIT = 200.0, 1000.0  # m, horizontally and in depth: small beside what a wrong model does

events = pd.read_csv(STUDY / "results" / "events.csv").query("use == 'judged'")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
flat_stations = stations.assign(elevation=0.0)


def exact_picks(path):
    t = pd.read_csv(path).merge(events[["event", "time"]], on="event")
    time = pd.to_datetime(t.time) + pd.to_timedelta(t.travel_time, unit="s")
    ids = "smi:local/d00-" + t.event
    picks = pd.DataFrame(dict(event_id=ids, network="XX", station=t.station, phase_hint=t.phase, time=time, uncertainty=0.05))
    return to_tables({"events": pd.DataFrame(dict(event_id=ids.unique())), "picks": picks})


tops = np.arange(0, case.BOTTOM, 500.0)
rock = case.rock_vp(tops + 250)
layers = (tops, rock, rock / 1.73)
thin = np.arange(0, case.BOTTOM, 100.0)
thin = seis.LayeredModel(depth_min=thin, vp=case.rock_vp(thin + 50), vs=case.rock_vp(thin + 50) / 1.73)
fine = dict(grids=locating.nll.travel_time_grids(flat_stations, thin, grid_spacing=100.0, angles=True,
                                                 settings=dict(projection=locating.exact_frame())))
real, flat = exact_picks(STUDY / "results" / "travel_times.csv"), exact_picks(STUDY / "data" / "flat_times.csv")
runs = {
    ("nonlinloc", "3D structure"): (real, stations, locating.model_of("nonlinloc", stations, None)),
    ("nonlinloc", "flat rock"): (flat, flat_stations, locating.model_of("nonlinloc", flat_stations, layers)),
    ("nonlinloc", "flat rock, fine grid"): (flat, flat_stations, fine),
    ("nonlinloc", "flat rock, fine grid, no model error"): (flat, flat_stations, fine | dict(model_uncertainty=(0.001, 0.002, 2.0))),
    ("hypoinverse", "flat rock"): (flat, flat_stations, locating.model_of("hypoinverse", flat_stations, layers)),
    ("hypoinverse", "flat rock, thin layers"): (flat, flat_stations, dict(velocity_model=thin)),
}
rows = []
for (program, truth), inputs in runs.items():
    located, _ = locating.locate(program, *inputs)
    e = errors(located, events, case.to_xy).merge(events[["event", "group"]], on="event")
    rows.append(e.assign(program=program, truth=truth))
table = pd.concat(rows)
columns = ["program", "truth", "group", "event", "horizontal_error", "depth_error", "time_error", "rms", "warnings"]
table[columns].round(4).to_csv(STUDY / "results" / "baseline.csv", index=False)
table["depth_error"] = table.depth_error.abs()
judged = table[table.group != "outside"].groupby(["program", "truth"])[["horizontal_error", "depth_error"]]
print(table.groupby(["program", "truth", "group"])[["horizontal_error", "depth_error", "rms"]].agg(["median", "max"]).round(3).to_string())
if table.horizontal_error.isna().any() or (judged.median() > MEDIAN).any(axis=None) or (judged.max() > LIMIT).any(axis=None):
    raise SystemExit("the baseline fails: with the right model and exact picks the truth does not come back")
