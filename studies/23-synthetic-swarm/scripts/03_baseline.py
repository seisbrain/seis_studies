# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline: draw 1 with a tenth of the noise and the true velocities, which must give the
truth, or the study stops.

Of the true events that nothing hides, those without a larger one from 10 s before to 5 s after
them, nearly all must be found, by the triggers from magnitude 0.5 on; the places, the magnitudes
and the planes of the relocated events must be right, and with the times of the rays in place of the
picks the places must be exact. Writes results/baseline.json.
"""

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import truth  # noqa: E402
import workflow as w  # noqa: E402
from seis.core.traveltime import first_arrival  # noqa: E402

TRUE = w.velocity.layered_model(case.TRUE_MODEL["top"], case.TRUE_MODEL["vp"], case.TRUE_MODEL["vs"])
table, facts, made = import_module("04_catalogs").catalogs(0, TRUE, only_base=True)
true = truth.truth(0)
seconds = (true.time - case.START).dt.total_seconds().to_numpy()
hidden = np.array([((true.magnitude >= m) & (seconds > t - 10) & (seconds < t + 5) & (seconds != t)).any()
                   for t, m in zip(seconds, true.magnitude)])
result = {"true_events": len(true), "not_hidden": int((~hidden).sum())}
bounds = {}
for name, smallest in (("triggers", 0.5), ("subspace", case.SMALLEST)):
    c = truth.matched(table[table.catalog == name], true)
    wanted = np.flatnonzero(~hidden & (true.magnitude >= smallest))
    result[name] = {"events": len(c), "wrong": int((c.true < 0).sum()), "smallest": smallest,
                    "share_found": round(float(np.isin(wanted, c.true).mean()), 3)}
    bounds[f"{name}: share found"] = result[name]["share_found"] > 0.9
known = truth.matched(table[table.catalog == "known"], true)
error = truth.places(known[known.true >= 0], true)
result["known_places"] = {"horizontal_median": round(float(np.hypot(error.east_error, error.north_error).median()), 1),
                          "depth_median": round(float(error.depth_error.abs().median()), 1)}
bounds["places within 400 m"] = max(result["known_places"].values()) < 400
# The same events with the times of the rays in place of the picks: what is left is the location's own error.
names = known[known.true >= 0].set_index("event_id").true
tables = made["known"].select(names.index.tolist())
of = true.iloc[names.loc[tables.picks["event_id"]]]
station = case.STATIONS.set_index("station").loc[tables.picks["station"]]
away = np.hypot(station.x.to_numpy() - of.x.to_numpy(), station.y.to_numpy() - of.y.to_numpy())
travel = [first_arrival(TRUE, z, d, phase)[0] for z, d, phase in zip(of.z, away, tables.picks["phase_hint"])]
exact = of.time.to_numpy() + pd.to_timedelta(np.array(travel, float), "s").to_numpy()
late = (tables.picks["time"].to_numpy() - exact) / np.timedelta64(1, "s")
result["picks_later_than_the_rays"] = {phase: round(float(np.median(late[tables.picks["phase_hint"] == phase])), 3) for phase in "PS"}
moved = w.hypo.locate(tables.replace(picks=tables.picks.assign(time=exact)), w.seis.read_inventory(str(case.WORK / "stations.xml")), TRUE)
error = truth.places(truth.matched(w.rows(moved), true).query("true >= 0"), true)
result["known_places_with_exact_times"] = {"horizontal_median": round(float(np.hypot(error.east_error, error.north_error).median()), 1),
                                           "depth_median": round(float(error.depth_error.abs().median()), 1)}
bounds["places with exact times within 20 m"] = max(result["known_places_with_exact_times"].values()) < 20
size = table[table.catalog == "subspace"].pipe(truth.matched, true).query("true >= 0")
off = size.magnitude.to_numpy() - true.magnitude.to_numpy()[size.true]
result["magnitudes"] = {"median_difference": round(float(np.nanmedian(off)), 3), "scatter": round(float(np.nanstd(off)), 3)}
bounds["magnitudes within 0.1"] = abs(result["magnitudes"]["median_difference"]) < 0.1
planes = truth.planes(table[table.catalog == "known_dd"].pipe(truth.matched, true), true)
result["planes"] = {"events_with_a_plane": int(planes.strike.notna().sum()), "events": len(planes),
                    "median_angle_to_the_true_one": round(float(planes.angle.median()), 1)}
bounds["planes within 5 degrees"] = result["planes"]["median_angle_to_the_true_one"] < 5
result["detector_facts"] = {k: v for k, v in facts.items() if k not in ("steps", "seconds")}
(case.STUDY / "results" / "baseline.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
bad = [k for k, ok in bounds.items() if not ok]
if bad:
    raise SystemExit(f"the baseline is wrong: {bad}")
