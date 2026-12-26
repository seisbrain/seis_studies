# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline that must work: an earth of layers, their tops known, and picks without errors.

The inversion must give its velocities within VELOCITY from every first model, and NonLinLoc with
the true layers the 48 events under and near the network that are only located within MEDIAN (their
median), or something in the study is wrong: it stops. For this the picks are stated as what they
are, exact (to 1 ms). In its first form this check had them stated as good to 0.05 s, and failed:
then the first model counts as knowledge too, and holds back a layer that the picks see badly. That
run is kept beside it. Hypoinverse is run with the stations where
they are and all at the height of the highest: it puts those of an event at one height, so the
hills cost it something even with the right model. Writes results/baseline_{model,events}.csv.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import layertimes  # noqa: E402
import running  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
VELOCITY, MEDIAN = 0.005, 100.0  # a part of the velocity; m, horizontally and in depth

events = pd.read_csv(STUDY / "results" / "events.csv")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
true = dict(zip("PS", case.mean_by_depth()))


def exact(use, times, stated=0.05):
    """Every pick of the events of one `use`, without errors but `stated` to have some (s): `times` has event,
    station, phase, travel_time."""
    t = times.merge(events[events.use == use][["event", "time"]], on="event")
    picks = pd.DataFrame(dict(event_id=t.event, network="XX", station=t.station, phase_hint=t.phase, uncertainty=stated,
                              time=pd.to_datetime(t.time) + pd.to_timedelta(t.travel_time, unit="s")))
    return running.tables(picks, picks.event_id)


times = pd.read_csv(STUDY / "results" / "travel_times.csv").query("earth == 'layers'")
rows = []
for stated, (name, (_, vp, vs)) in itertools.product((0.001, 0.05), case.first_models().items()):
    catalog = exact("catalog", times, stated)
    first = running.layers(vp, vs)
    located = running.quietly(running.hypo.locate, catalog, stations, first)[0].catalog
    found, row = running.invert(located.select(running.chosen(located)), stations, first)
    model = found.layers
    o = errors(running.origins(found.catalog), events, case.to_xy)
    rows.append(pd.DataFrame(dict(
        stated=stated, first=name, depth=model.depth_min, vp=model.vp, true_vp=true["P"], vp_error=model.vp / true["P"] - 1,
        vs=model.vs, true_vs=true["S"], vs_error=model.vs / true["S"] - 1, largest_delay=found.delays[["p_delay", "s_delay"]].abs().max(axis=None),
        largest_depth_error=o.depth_error.abs().max(), warnings=row["warnings"])))
table = pd.concat(rows)
table.round(5).to_csv(STUDY / "results" / "baseline_model.csv", index=False)
print(table.round(4).to_string())

# The events, located with the true layers
judged = events[events.use == "judged"]
level = stations.assign(elevation=stations.elevation.max())
site = np.c_[case.STATIONS.x, case.STATIONS.y, -level.elevation]
flat = pd.concat([pd.DataFrame(layertimes.times(case.TOPS, true[w], site, judged[["x", "y", "depth"]].to_numpy()),
                               stations.station, judged.event).rename_axis(columns="event").stack().rename("travel_time").reset_index().assign(phase=w)
                  for w in "PS"])
model = running.layers(true["P"], true["S"])
rows = []
for program, where, sites, t in (("nonlinloc", "stations at their heights", stations, times),
                                 ("hypoinverse", "stations at their heights", stations, times),
                                 ("hypoinverse", "stations at one height", level, flat)):
    out = running.locate_with(program, exact("judged", t), sites, running.input_of(program, sites, model))
    rows.append(errors(out, events, case.to_xy).merge(events[["event", "group"]], on="event").assign(program=program, stations=where))
table = pd.concat(rows)
table["depth_error"] = table.depth_error.abs()
inside = table[table.group != "outside"].groupby(["program", "stations"])[["horizontal_error", "depth_error"]].agg(["median", "max"])
inside.columns = [f"{a.split('_')[0]}_{b}" for a, b in inside.columns]
inside.round(1).reset_index().to_csv(STUDY / "results" / "baseline_events.csv", index=False)
print(inside.round(1).to_string())
worst = max(pd.concat(rows).query("program == 'nonlinloc' and group != 'outside'")[["horizontal_error"]].median().max(),
            inside.loc["nonlinloc"].depth_median.max())
velocities = pd.read_csv(STUDY / "results" / "baseline_model.csv").query("stated == 0.001")[["vp_error", "vs_error"]].abs().max(axis=None)
if velocities > VELOCITY or worst > MEDIAN:
    raise SystemExit(f"the baseline fails: velocities off by up to {100 * velocities:.2f} %, NonLinLoc's median error {worst:.0f} m")
