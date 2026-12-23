# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: the events of each swarm, results/truth.csv.

Times, magnitudes and parents are of the program etas (SEIS_ETAS_PYTHON is a Python that has it).
Places and mechanisms are made here: background events anywhere on the two planes, aftershocks
near their parent on its plane, and some events that repeat an earlier one.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

FOLDER = case.WORK / "etas"
FOLDER.mkdir(parents=True, exist_ok=True)


def times_and_magnitudes(draw):
    settings, out = FOLDER / f"{draw:02d}.json", FOLDER / f"{draw:02d}.csv"
    settings.write_text(json.dumps({
        "etas": case.ETAS, "background": case.BACKGROUND, "branching": case.BRANCHING,
        "b_value": case.B_VALUE, "smallest": case.SMALLEST, "largest": case.LARGEST,
        "start": case.START.isoformat(), "days": case.DAYS, "seed": case.SEED * 1000 + draw}))
    script = Path(__file__).with_name("etas_catalog.py")
    subprocess.run([os.environ["SEIS_ETAS_PYTHON"], "-I", str(script), str(settings), str(out)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return pd.read_csv(out, parse_dates=["time"])


def places(events, rng):
    """Where each event is and how it slips, one after the other."""
    planes, rows, at = list(case.PLANES.itertuples()), [], {}
    for e in events.itertuples():
        parent = at.get(e.parent) if not e.is_background else None
        earlier = [r for r in rows if parent is None or r["plane"] == parent["plane"]]
        if earlier and rng.uniform() < case.REPEATS:
            row = dict(earlier[rng.integers(len(earlier))], repeats=True)
        else:
            if parent is None:
                plane = planes[rng.choice(len(planes), p=case.PLANES.share)]
                along, down = rng.uniform(-0.5, 0.5, 2) * [plane.length, plane.width]
            else:  # within some radii of the parent, whose source is a circle
                plane = next(p for p in planes if p.plane == parent["plane"])
                radius = case.BRUNE_K * 3400.0 / parent["corner"]
                while True:
                    away, angle = radius * rng.uniform(0.3, 1) * 3 + 10, rng.uniform(0, 2 * np.pi)
                    along, down = parent["along"] + away * np.cos(angle), parent["down"] + away * np.sin(angle)
                    if abs(along) <= plane.length / 2 and abs(down) <= plane.width / 2:
                        break
                    if rng.uniform() < 0.02:  # no room: anywhere on the plane
                        along, down = rng.uniform(-0.5, 0.5, 2) * [plane.length, plane.width]
                        break
            x, y, z = case.on_plane(plane, along, down, rng.normal(0, case.THICKNESS))
            strike, dip, rake = np.array([plane.strike, plane.dip, plane.rake]) + rng.normal(0, case.MECHANISM_SCATTER, 3)
            row = dict(plane=plane.plane, along=along, down=down, x=x, y=y, z=z, strike=strike, dip=min(dip, 90.0), rake=rake, repeats=False)
        drop = case.STRESS_DROP * 10 ** rng.normal(0, case.STRESS_DROP_SCATTER)
        row = {**row, "corner": float(case.corner(e.magnitude, drop))}
        rows.append(row)
        at[e.etas_id] = row
    return pd.DataFrame(rows, index=events.index)


out = []
for draw in range(1, case.DRAWS + 1):
    events = times_and_magnitudes(draw)
    names = {e: f"d{draw:02d}-{i:03d}" for i, e in enumerate(events.etas_id)}
    made = places(events, np.random.default_rng([case.SEED, 1, draw]))
    events = pd.concat([events, made], axis=1)
    latitude, longitude = case.to_latlon(events.x, events.y)
    events = events.assign(draw=draw, event=events.etas_id.map(names), latitude=latitude, longitude=longitude,
                           parent=events.parent.map(names).where(~events.is_background, ""))
    out.append(events)
table = pd.concat(out, ignore_index=True)
table["parent"] = table.parent.fillna("")
columns = ["draw", "event", "time", "magnitude", "parent", "plane", "x", "y", "z", "latitude", "longitude",
           "strike", "dip", "rake", "corner", "repeats"]
table = table[columns].round({"magnitude": 3, "x": 1, "y": 1, "z": 1, "latitude": 6, "longitude": 6,
                              "strike": 1, "dip": 1, "rake": 1, "corner": 2})
table["time"] = table.time.dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
table.to_csv(case.STUDY / "results" / "truth.csv", index=False)
print(table.groupby("draw").agg(events=("event", "size"), largest=("magnitude", "max"),
                                aftershocks=("parent", lambda p: (p != "").sum()), repeats=("repeats", "sum")))
