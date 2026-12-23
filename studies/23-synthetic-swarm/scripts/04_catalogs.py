# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The catalogs of each draw, made as a user makes them (workflow.py), one draw after the other.

    triggers        picks, association, location, ML
    known           those of grade A or B, which the detectors are made of
    single          with each known event as a template of its own (min_cc=1)
    subspace        with the subspace detectors, by default settings
    many            the same with 100 false alarms a day at a station in place of 1
    used            as subspace, from the known events without the picks that the location rejected
    <name>_dd       moved by HypoDD with correlation times, as the guide of the detection shows it
    <name>_dd4, 8   the same with the checks of two other guides: only correlations better than those
                    of noise, and pairs of events that at least 4 or 8 times link (min_obs_cc)

Writes data/catalogs/<draw>.csv, one row for each event of each catalog, data/catalogs/<draw>.json,
the settings that came out of the data, and for the first draw what the oracles take, kept/<name>.pkl.
The baseline, draw 0, is run by 03_baseline.py with the true velocities.
"""

import json
import pickle
import resource
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import workflow as w  # noqa: E402

OUT = case.WORK / "catalogs"


def catalogs(draw, model, only_base=False):
    folder = case.WORK / "records" / f"{draw:02d}"
    raw, quiet = (seis.spool([str(p) for p in sorted(folder.glob(f"{day}-*.mseed"))]) for day in ("swarm", "before"))
    inventory = seis.read_inventory(str(case.WORK / "stations.xml"))
    begin, seconds, warned = time.time(), {}, {}

    def step(name, function, *args, **kw):
        start = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = function(*args, **kw)
        seconds[name] = round(time.time() - start, 1)
        print(f"  {name}: {seconds[name]} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB at the peak", flush=True)
        for c in caught:
            kind = c.category.__name__
            warned[kind] = warned.get(kind, 0) + 1
        return out

    made, facts = {}, {}
    made["triggers"], picks = step("triggers", w.triggers, raw, inventory, model)
    known = made["known"] = w.well_located(made["triggers"])
    records, before = w.filtered(raw), w.filtered(quiet)
    ways = {"subspace": (known, {}), "single": (known, {"min_cc": 1.0}), "many": (known, {"false_alarm_rate": 100.0}),
            "used": (w.with_used_picks(known), {})}
    for name in ("subspace",) if only_base else ways:
        of, options = ways[name]
        made[name], detections, detectors = step(name, w.detected, of, records, before, **options)
        facts[f"{name}_detectors"] = len(detectors.table)
        if name == "subspace":
            kept = {"detections": detections, "detectors": detectors}
    facts |= {"known_picks": len(known.picks), "rejected_picks": len(known.picks) - len(ways["used"][0].picks)}
    for name in ("known",) if only_base else ("known", "subspace", "used"):
        times, floor = step(f"{name}_times", w.differential_times, made[name], records)
        good = times[times["cc"] >= floor]
        facts |= {f"{name}_times": len(times), f"{name}_times_above_noise": len(good), f"{name}_noise_cc": round(floor, 3)}
        kept |= {f"{name}_times": times, f"{name}_floor": floor}
        made[f"{name}_dd"] = step(f"{name}_dd", w.relocated, made[name], times, inventory, model)
        for least in (4, 8):
            made[f"{name}_dd{least}"] = step(f"{name}_dd{least}", w.relocated, made[name], good, inventory, model, min_obs_cc=least)
    kept |= {"picks": picks} | made
    table = pd.concat([w.rows(t).assign(catalog=name) for name, t in made.items()], ignore_index=True)
    table["known"] = table["event_id"].isin(known.events["event_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{draw:02d}.csv", index=False)
    facts |= {"picks": len(picks), "seconds": round(time.time() - begin), "steps": seconds, "warnings": warned}
    (OUT / f"{draw:02d}.json").write_text(json.dumps(facts, indent=1) + "\n")
    if draw == 1:
        (OUT / "kept").mkdir(exist_ok=True)
        for name, value in kept.items():
            (OUT / "kept" / f"{name}.pkl").write_bytes(pickle.dumps(value))
    return table, facts, made


if __name__ == "__main__":
    model = w.user_model(case.USER_LAYERS, case.USER_VP_VS)
    for draw in range(1, case.DRAWS + 1):
        table, facts, _ = catalogs(draw, model)
        print(f"draw {draw}:", table.groupby("catalog", sort=False).size().to_dict(), facts["seconds"], "s", flush=True)
