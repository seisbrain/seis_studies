# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline that must work: no panel, the true layers and picks without errors give the truth.

Hypoinverse takes no layer that is slower than the one above it, so the soft seam is one with that
layer for it (case.rising). It is judged with times through those layers; how far off it is with the
times of the true ones is given beside it, and what its defaults give. NonLinLoc is judged with almost no error of the model in its probability, as
that error makes the best place broad; the setting that the study uses is given beside it. If the median is off by more
than MEDIAN or an event by more than LIMIT, something in the study is wrong: it stops.
Writes results/{baseline,baseline_summary}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import locating  # noqa: E402
import rays  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
MEDIAN, LIMIT = 5.0, 20.0  # m, horizontally and in depth

events = pd.read_csv(STUDY / "results" / "events.csv").query("use == 'judged'")


def exact(t):
    t = t.merge(events[["event", "time"]], on="event")
    return t.assign(time=pd.to_datetime(t.time) + pd.to_timedelta(t.travel_time, unit="s"), uncertainty=t.phase.map(case.PICKS["error"]))


true = pd.read_csv(STUDY / "results" / "travel_times.csv").query("truth == 'solid'")
at, stations = events[["x", "y", "depth"]].to_numpy(), case.STATIONS[["x", "y", "depth"]].to_numpy()
simpler = pd.concat([pd.DataFrame(dict(
    event=np.repeat(events.event.to_numpy(), len(stations)), station=np.tile(case.STATIONS.station, len(at)), phase=wave,
    travel_time=rays.first_times(case.rising(case.LAYERS), wave, at, stations)[0].ravel())) for wave in "PS"])
times = {"the true layers": exact(true), "its own layers": exact(simpler)}
rows = []
sharp = dict(model_uncertainty=(1e-4, 1e-4, 2.0))
start = {k: v for k, v in locating.SETTINGS["hypoinverse"].items() if k != "settings"}
start["defaults"] = True
for program, network, truth, setting, changed in (
        ("hypoinverse", "surface", "its own layers", "defaults", dict(defaults=True)),
        ("hypoinverse", "surface", "its own layers", "defaults, but start and pick error", start),
        ("hypoinverse", "surface", "its own layers", "as in the study", {}),
        ("hypoinverse", "surface", "the true layers", "as in the study", {}),
        ("nonlinloc", "surface", "the true layers", "defaults", dict(defaults=True)),
        ("nonlinloc", "surface", "the true layers", "as in the study", {}),
        ("nonlinloc", "surface", "the true layers", "almost no model error", sharp),
        ("nonlinloc", "all", "the true layers", "as in the study", {}),
        ("nonlinloc", "all", "the true layers", "almost no model error", sharp)):
    stations = case.station_table(network)
    t = times[truth]
    picks = locating.tables_of(t[t.station.isin(stations.station)])
    model = locating.model_of(program, stations, case.MODELS["true"][1], changed.get("defaults", False))
    located, _ = locating.locate(program, picks, stations, model, **changed)
    rows.append(errors(located, events, case.to_xy).merge(events[["event", "group"]], on="event").assign(
        program=program, network=network, times=truth, setting=setting))
table = pd.concat(rows)
columns = ["program", "network", "times", "setting", "group", "event", "horizontal_error", "depth_error", "time_error", "rms", "warnings"]
table[columns].round(4).to_csv(STUDY / "results" / "baseline.csv", index=False)
table["depth_error"] = table.depth_error.abs()
by = ["program", "network", "times", "setting"]
found = table.groupby(by, sort=False)[["horizontal_error", "depth_error"]].agg(["median", "max"])
print(found.round(2).to_string())
found.columns = [f"{a.split('_')[0]}_{'largest' if b == 'max' else b}" for a, b in found.columns]
found.round(2).reset_index().to_csv(STUDY / "results" / "baseline_summary.csv", index=False)
judged = table[((table.program == "hypoinverse") & (table.times == "its own layers") & (table.setting == "as in the study"))
               | (table.setting == "almost no model error")]
judged = judged.groupby(by)[["horizontal_error", "depth_error"]]
if (judged.median() > MEDIAN).any(axis=None) or (judged.max() > LIMIT).any(axis=None):
    raise SystemExit("the baseline fails: with the right model and exact picks the truth does not come back")
