# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: events on the faults of case.py, and the P and S times of each at every station.

The times are those of ttcrpy's rays, each moved to its path of least time (raytimes.py), through
the 3D structure. Relocation lives on the differences between neighbours, so those are checked:
for each station the difference of two events of a pair less than 600 m apart, against the exact
one where the velocity rises evenly with depth, and against that from a grid of half the spacing.

Writes results/{stations,events,travel_times}.csv, results/solver_check.json, and
data/flat_times.csv: the times through the rock alone, for the baseline.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from raytimes import from_starts  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
SPACINGS = (2000.0, 1000.0)  # of ttcrpy's grids (m)
COARSE, HALF = (f"ttcrpy {s:g} m" for s in SPACINGS)
ALLOWED = 0.5e-3  # s, on the difference of two events
box = dict(spacings=SPACINGS, half_width=case.HALF_WIDTH, bottom=case.BOTTOM,
           threads=int(os.environ.get("THREADS", os.cpu_count())))

stations = case.station_table()
site = np.c_[case.STATIONS.x, case.STATIONS.y, -stations.elevation]

rng = np.random.default_rng([case.SEED, 1])
along, down, across = case.fault_axes()
rows = []
for fault, offset in case.FAULTS.items():
    places = rng.uniform(-0.5, 0.5, (case.EVENTS, 2)) * [case.LENGTH, case.HEIGHT]
    rows += [(fault, *(case.MIDDLE + a * along + d * down + offset * across)) for a, d in places]
events = pd.DataFrame(rows, columns=["fault", "x", "y", "depth"]).round(1)
events.insert(0, "event", [f"e{i:03d}" for i in range(len(events))])
events["time"] = pd.Timestamp("2030-01-01") + pd.to_timedelta(3600.0 * np.arange(len(events)), unit="s")
events["latitude"], events["longitude"] = case.to_latlon(events.x, events.y)
where = events[["x", "y", "depth"]].to_numpy()

first, second = np.nonzero(np.triu(cdist(where, where) < case.DELAYS["separation"], 1))


def differences(a, b):
    """How far the times `a` and `b`, (stations, events), are apart in the differences of pairs."""
    d = np.abs((a - b)[:, first] - (a - b)[:, second])
    return dict(largest_ms=1e3 * float(d.max()), median_ms=1e3 * float(np.median(d)),
                largest_of_a_time_ms=1e3 * float(np.abs(a - b).max()))


# Check 1: vp = 4 km/s + 0.12 /s times depth, whose times are known exactly
def even(p):
    return 4000 + 0.12 * p[..., 2]


def earliest(found):
    return np.min([t for start, t in found.items() if "not moved" not in start], axis=0)


step = cdist(site, where)
exact = np.arccosh(1 + 0.12**2 * step**2 / (2 * even(site)[:, None] * even(where)[None])) / 0.12
check = dict(allowed_ms=1e3 * ALLOWED, pairs=len(first), stations=len(site),
             even_gradient=differences(earliest(from_starts(even, site, where, **box)), exact))

# The truth, and check 2
times = {}
for wave in "PS":
    found = from_starts(lambda p: case.true_velocity(p, wave), site, where, **box)
    times[wave] = earliest(found)
    check[f"half_spacing_{wave}"] = differences(found[COARSE], found[HALF])
print(json.dumps(check, indent=1))
for name in ("even_gradient", "half_spacing_P", "half_spacing_S"):
    if check[name]["largest_ms"] > check["allowed_ms"]:
        raise SystemExit(f"{name}: a difference is off by {check[name]['largest_ms']:.2f} ms")

rows, flat = [], []
for wave, ratio in (("P", 1.0), ("S", 1.73)):
    level = earliest(from_starts(lambda p: case.rock_vp(p[..., 2]) / ratio, site * [1, 1, 0], where, **box))
    for out, t in ((rows, times[wave]), (flat, level)):
        out += [(e, s, wave, t[i, j]) for j, e in enumerate(events.event) for i, s in enumerate(stations.station)]
columns = ["event", "station", "phase", "travel_time"]
(STUDY / "results" / "solver_check.json").write_text(json.dumps(check, indent=1) + "\n")
stations.to_csv(STUDY / "results" / "stations.csv", index=False)
events.to_csv(STUDY / "results" / "events.csv", index=False)
pd.DataFrame(rows, columns=columns).round(6).to_csv(STUDY / "results" / "travel_times.csv", index=False)
pd.DataFrame(flat, columns=columns).round(6).to_csv(STUDY / "data" / "flat_times.csv", index=False)
