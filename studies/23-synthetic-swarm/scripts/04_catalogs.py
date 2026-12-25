# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The catalogs of each draw, made as a user makes them (workflow.py), one draw after the other.

    triggers        picks, association, location, ML
    known           those of grade A or B, which the detectors are made of
    detection       the known events and the new ones, found with a detector of each known one, the default
    groups          the same with detectors of groups of known events that are alike (min_cc=0.5)
    many            as detection, with 100 false alarms a day at a station in place of 1
    <name>_dd       moved by HypoDD with the correlation times that are better than those of noise, as the
                    guide of the detection shows it
    <name>_dd_all   the same with all correlation times
    <name>_dd_1     as <name>_dd, but every event is linked to the others, however few times it has (min_obs=1;
                    by default only pairs with 8 times link)

The groups are moved in the first way alone.

Writes data/catalogs/<draw>.csv, one row for each event of each catalog, data/catalogs/<draw>.json,
the settings that came out of the data, data/catalogs/<draw>.pkl, what 07_dip.py relocates again, and for
the first draw what the oracles take, kept/<name>.pkl. The baseline, draw 0, is run by 03_baseline.py with
the true velocities.
"""

import json
import pickle
import re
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
    ways = {"detection": {}, "groups": {"min_cc": 0.5}, "many": {"false_alarm_rate": 100.0}}
    kept = {}
    for name in ("detection",) if only_base else ways:
        made[name], detections, detectors = step(name, w.detected, known, records, before, **ways[name])
        facts[f"{name}_detectors"] = len(detectors.table)
        kept |= {f"{name}_detections": detections, f"{name}_detectors": detectors}
    for name in ("known",) if only_base else ("known", "detection", "groups"):
        times, good, limit = step(f"{name}_times", w.differential_times, made[name], records)
        facts |= {f"{name}_times": len(times), f"{name}_times_above_noise": len(good)}
        facts |= {f"{name}_noise_cc_{phase}": round(cc, 3) for phase, cc in limit.items()}
        kept |= {f"{name}_times": times, f"{name}_good_times": good}
        moves = [("dd", good, {}), ("dd_all", times, {}), ("dd_1", good, {"min_obs": 1})]
        for way, of, options in moves[:1] if name == "groups" else moves:
            made[f"{name}_{way}"] = step(f"{name}_{way}", w.relocated, made[name], of, inventory, model, **options)
    if not only_base:  # of LSQR, whose damping sets it
        comments = " ".join(c for of in made["detection_dd_1"].origins.query("preferred").comments for c in of)
        facts["detection_dd_1_condition_number"] = max(int(n) for n in re.findall(r"condition number (\d+)", comments))
    kept |= {"picks": picks} | made
    table = pd.concat([w.rows(t).assign(catalog=name) for name, t in made.items()], ignore_index=True)
    table["known"] = table["event_id"].isin(known.events["event_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{draw:02d}.csv", index=False)
    facts |= {"picks": len(picks), "seconds": round(time.time() - begin), "steps": seconds, "warnings": warned}
    (OUT / f"{draw:02d}.json").write_text(json.dumps(facts, indent=1) + "\n")
    if not only_base:
        (OUT / f"{draw:02d}.pkl").write_bytes(pickle.dumps((made["detection"], kept["detection_good_times"])))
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
