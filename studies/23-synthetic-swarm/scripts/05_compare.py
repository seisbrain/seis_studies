# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The catalogs of each draw against the truth, and what each says of the swarm.

Writes in results/:
    found.csv                events, true ones, wrong ones, the magnitude at which half are found
    found_by_magnitude.csv   all draws together, in steps of 0.2
    found_by_hour.csv        the same by the hour of the day
    magnitudes.csv           magnitude less the true one, of the known events and the new ones
    places.csv               the shift that all events share, and the errors without it
    planes.csv               the faults that `seis.catalog.fault_planes` finds in each catalog, and the true
                             fault that most of their events are of
    orientations.csv         how many events have a plane of their own (`event_planes`), and how far off it is
    statistics.csv           completeness, b, aftershocks (ETAS), of each catalog and of the truth
    picks.json               how many picks of the new events of the first draw are more than 1 s off
    runs.csv                 what each draw took: detectors, times, warnings, seconds
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import truth  # noqa: E402
import workflow  # noqa: E402
from seis import catalog as statistics  # noqa: E402
from seis.core.traveltime import first_arrival  # noqa: E402

RESULTS = case.STUDY / "results"
FOUND = ["triggers", "known", "single", "subspace", "many", "used"]
MOVED = [f"{name}{way}" for name in ("known", "subspace", "used") for way in ("", "_dd", "_dd4", "_dd8")]
#: Stated errors (m) for the planes, as HypoDD gives none for more than 50 events.
ERRORS = {"horizontal_uncertainty": 15.0, "depth_uncertainty": 25.0}


def found(c, true):
    is_true = c.true >= 0
    got = np.isin(np.arange(len(true)), c.true[is_true])
    return {"events": len(c), "true": int(is_true.sum()), "wrong": int((~is_true).sum()),
            "wrong_within_10_s_of_a_true_one": int((c.nearest[~is_true] < 10).sum()),
            "half_found": truth.half_found(true.magnitude.to_numpy(), got)}


def magnitudes(c, true):
    c = c[(c.true >= 0) & c.magnitude.notna()]
    off = c.magnitude - true.magnitude.to_numpy()[c.true]
    for group, rows in (("known", c.known), ("new", ~c.known)):
        if rows.any():
            yield {"group": group, "events": int(rows.sum()), "median_difference": off[rows].median(),
                   "scatter": off[rows].std(), "stated": c.magnitude_uncertainty[rows].median()}


def places(name, c, true):
    c = c[c.true >= 0].reset_index(drop=True)
    events = len(c)
    c = moved(c) if "_" in name else c
    error = truth.places(c, true)
    shift = error.median()
    away = np.sqrt(((error - shift) ** 2).sum(axis=1))
    return {"events": events, "used": len(c), "east_shift": shift.east_error, "north_shift": shift.north_error,
            "depth_shift": shift.depth_error, "relative_median": away.median(), "relative_worst_tenth": away.quantile(0.9)}


def moved(c):
    return c[c.method_id.str.contains("hypodd")].reset_index(drop=True)


def faults(c, true):
    """One row for each plane that is found, with the angle to the fault of most of its events."""
    c = moved(c)
    events = {"events": c[["event_id", "time", "latitude", "longitude", "depth"]]}
    found, members = statistics.fault_planes(events, **ERRORS)
    of = members.merge(c[["event_id", "true"]], on="event_id")
    of = of[of.true >= 0].assign(plane=lambda m: true.plane.to_numpy()[m.true])
    for p in found.itertuples():
        on = of[of.plane_id == p.plane_id].plane
        fault = case.PLANES.set_index("plane").loc[on.mode()[0]]
        yield {"plane": on.mode()[0], "share_of_it": (on == on.mode()[0]).mean(), "events": p.n_events, "strike": p.strike,
               "dip": p.dip, "length": p.length, "width": p.width, "thickness": p.thickness,
               "angle": float(truth.angle(p.strike, p.dip, fault.strike, fault.dip)), "stated_angle": p.normal_uncertainty}


def orientations(c, true):
    p = truth.planes(moved(c), true)
    has = p[p.strike.notna()]
    return {"events": len(p), "events_with_a_plane": len(has), "median_angle": has.angle.median(),
            "inside_stated": (has.angle <= has.normal_uncertainty).mean() if len(has) else np.nan}


def numbers(events, whole=False):
    """What a user writes of the catalog. The truth is `whole`: complete from its smallest event on."""
    table = {"events": events.dropna(subset=["magnitude"])}
    smallest = round(case.SMALLEST + 0.1, 1)
    mc = smallest if whole else statistics.completeness_magnitude(table)
    fit, plus = statistics.b_value(table, mc), statistics.b_positive(table)
    out = {"events": len(events), "completeness": mc, "events_above": fit["n_events"], "b": fit["b_value"],
           "b_uncertainty": fit["b_value_uncertainty"], "a": fit["a_value"], "b_positive": plus["b_value"],
           "b_positive_uncertainty": plus["b_value_uncertainty"]}
    x, y = case.to_xy(events.latitude, events.longitude)
    lat, lon = case.to_latlon([x.min() - 100, x.max() + 100], [y.min() - 100, y.max() + 100])
    region = [(lat[0], lon[0]), (lat[1], lon[0]), (lat[1], lon[1]), (lat[0], lon[1])]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p, _ = statistics.fit_etas(table, mc, region, start=case.START, end=case.START + pd.Timedelta(days=case.DAYS))
    p = p.set_index("parameter")
    out |= {"background_rate": p.value["background_rate"], "branching": p.value["branching_ratio"],
            "branching_lower": p.lower["branching_ratio"], "branching_upper": p.upper["branching_ratio"],
            "etas_warnings": " ".join(sorted({c.category.__name__ for c in caught}))}
    return out


def picks_off(name, true):
    """Of the new events of a catalog of the first draw: the picks more than 1 s from the time at which the
    wave of the true event comes, and the events that have such a pick."""
    kept = pickle.loads((case.WORK / "catalogs" / "kept" / f"{name}.pkl").read_bytes())
    known = pickle.loads((case.WORK / "catalogs" / "kept" / "known.pkl").read_bytes()).events.event_id
    c = truth.matched(workflow.rows(kept), true)
    c = c[(c.true >= 0) & ~c.event_id.isin(known)].set_index("event_id").true
    p = kept.picks[kept.picks.event_id.isin(c.index)]
    of, at = true.iloc[c[p.event_id]], case.STATIONS.set_index("station").loc[p.station]
    away = np.hypot(at.x.to_numpy() - of.x.to_numpy(), at.y.to_numpy() - of.y.to_numpy())
    model = workflow.velocity.layered_model(case.TRUE_MODEL.top, case.TRUE_MODEL.vp, case.TRUE_MODEL.vs)
    travel = np.array([first_arrival(model, z, d, phase)[0] for z, d, phase in zip(of.z, away, p.phase_hint)], float)
    off = np.abs((p.time.to_numpy() - of.time.to_numpy()) / np.timedelta64(1, "s") - travel) > 1
    return {"new_events": len(c), "picks": len(p), "picks_off": int(off.sum()), "events_with_one": int(p.event_id[off].nunique())}


tables = {n: [] for n in ("found", "by_magnitude", "magnitudes", "places", "planes", "orientations", "statistics", "runs")}
for draw in range(1, case.DRAWS + 1):
    true = truth.truth(draw)
    made = pd.read_csv(case.WORK / "catalogs" / f"{draw:02d}.csv", parse_dates=["time"])
    of = {n: truth.matched(c.reset_index(drop=True), true) for n, c in made.groupby("catalog")}
    for name in FOUND:
        tables["found"].append({"draw": draw, "catalog": name} | found(of[name], true))
        got = np.isin(np.arange(len(true)), of[name].true)
        tables["by_magnitude"].append(true[["magnitude"]].assign(hour=true.time.dt.hour, catalog=name, found=got))
        tables["magnitudes"] += [{"draw": draw, "catalog": name} | row for row in magnitudes(of[name], true)]
    for name in MOVED:
        tables["places"].append({"draw": draw, "catalog": name} | places(name, of[name], true))
        if "_" in name:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # (of planes that are left out)
                tables["planes"] += [{"draw": draw, "catalog": name} | row for row in faults(of[name], true)]
                tables["orientations"].append({"draw": draw, "catalog": name} | orientations(of[name], true))
    whole = true.rename(columns={"event": "event_id", "z": "depth"})
    for name, c in {"truth": whole, "known": of["known_dd"], "single": of["single"], "subspace": of["subspace_dd"],
                    "used": of["used_dd"]}.items():
        tables["statistics"].append({"draw": draw, "catalog": name} | numbers(c, name == "truth"))
        tables["statistics"][-1]["true_aftershocks"] = (true.parent != "").mean()
    facts = json.loads((case.WORK / "catalogs" / f"{draw:02d}.json").read_text())
    tables["runs"].append({"draw": draw} | {k: v for k, v in facts.items() if k not in ("steps", "warnings")}
                          | {"warnings": " ".join(f"{k}:{v}" for k, v in sorted(facts["warnings"].items()))})

pooled = pd.concat(tables.pop("by_magnitude"))
tables["found_by_hour"] = pooled.groupby(["catalog", "hour"]).found.agg(events="size", found="sum").reset_index()
pooled["magnitude"] = (np.floor(pooled.magnitude / 0.2 + 1e-9) * 0.2 + 0.1).round(1)
tables["found_by_magnitude"] = pooled.groupby(["catalog", "magnitude"], sort=False).found.agg(events="size", found="sum").reset_index()
for name, rows in tables.items():
    table = pd.DataFrame(rows)
    if name == "found_by_magnitude":
        table = table.sort_values(["catalog", "magnitude"])
    metres = [c for c in table if c.endswith("shift") or c.startswith("relative") or c in ("length", "width", "thickness")]
    table[metres] = table[metres].round(1)
    table.round(4).to_csv(RESULTS / f"{name}.csv", index=False)
    print(name, table.drop(columns="draw", errors="ignore").groupby("catalog").median(numeric_only=True).round(2).to_string()
          if "catalog" in table else table.to_string(), sep="\n")
off = {name: picks_off(name, truth.truth(1)) for name in ("subspace", "used")}
(RESULTS / "picks.json").write_text(json.dumps(off, indent=1) + "\n")
print(off)
