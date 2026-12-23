# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline that must work: the right model and times without errors give the faults back.

The times are those through the rock alone, whose velocity depends on depth only, on flat ground;
the programs get this model in thin layers. If the distance between the faults is more than LIMIT
off, something in the study is wrong: it stops. Writes results/baseline.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measures  # noqa: E402
import relocating  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
LIMIT = 10.0  # m

events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv").assign(elevation=0.0)
flat = pd.read_csv(STUDY / "data" / "flat_times.csv").merge(events, on="event")
flat["arrival"] = flat.time + pd.to_timedelta(flat.travel_time, unit="s")
flat["event_id"] = "smi:local/d00-" + flat.event
picks = flat[["event_id", "station", "phase", "arrival"]].rename(columns=dict(phase="phase_hint", arrival="time"))
tables = to_tables({"events": pd.DataFrame(dict(event_id=picks.event_id.unique())), "picks": picks.assign(network="XX", uncertainty=0.05)})
tops = np.arange(0, case.BOTTOM, 250.0)
model = relocating.velocity.layered_model(tops, case.rock_vp(tops + 125), case.rock_vp(tops + 125) / 1.73)

out = []
located = relocating.first_locations(tables, stations, model)
for name, pair in case.CASES.items():
    some = relocating.some_of(located, pair, events)
    labels = dict(case=name, model="right", data="exact", settings="default")
    out.append(relocating.start_rows(some, **labels, program="hypoinverse"))
    for program in relocating.PROGRAMS:
        out.append(relocating.rows(relocating.relocate(program, some, stations, model), **labels, program=program))
table = measures.relative(pd.concat(out), events)
found = measures.faults(table)
size = table.groupby(["case", "program"], sort=False)[["horizontal_error", "depth_error"]].agg(lambda e: e.abs().median())
found = found.merge(size.reset_index(), on=["case", "program"])
found.round(3).drop(columns=["model", "data", "settings", "draw"]).to_csv(STUDY / "results" / "baseline.csv", index=False)
print(found.round(2).to_string())
relocated = found[found.program != "hypoinverse"]
if (relocated.distance - relocated.true_distance).abs().max() > LIMIT or relocated.lost.any():
    raise SystemExit("the baseline fails: with the right model and exact times the faults do not come back")
