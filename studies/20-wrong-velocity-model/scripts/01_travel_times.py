# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: events at known places, and the P and S times of each at every station.

The times are ttcrpy's (raytimes.py), through the 3D structure of case.py. Two checks come first,
against a tenth of the smallest pick error: a model whose velocity rises evenly with depth, where
the times are known exactly, and the structure itself with a grid of half the spacing.

Writes results/{stations,events,travel_times}.csv and results/solver_check.json, and
data/flat_times.csv: the times through the rock alone, without basin, fault and hills, for the
baseline.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from raytimes import first_arrivals  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
SPACING = 2000.0  # of ttcrpy's grid (m), and half of it for the check
box = dict(half_width=case.HALF_WIDTH, bottom=case.BOTTOM, threads=int(os.environ.get("THREADS", os.cpu_count())))
allowed = min(near for near, _ in case.PICKS["error"].values()) / 10

stations = case.station_table()
site = np.c_[case.STATIONS.x, case.STATIONS.y, -stations.elevation]


def place(groups, first, rng):
    """Events of `groups`, placed from the middle of the network towards its edge and beyond."""
    points = case.STATIONS[["x", "y"]].to_numpy()
    middle = points.mean(0)
    hull = ConvexHull(points - middle).equations  # a x + b y + c <= 0 inside
    rows = []
    for group, g in groups.items():
        turn = rng.uniform(0, 2 * np.pi) + 2 * np.pi * (np.arange(g["n"]) + rng.uniform(-0.3, 0.3, g["n"])) / g["n"]
        low, high = g["reach"]
        reach = np.sqrt(rng.uniform(low**2, high**2, g["n"]))  # even over the area
        low, high = g["depth"]
        depths = rng.permutation(low + (high - low) * (np.arange(g["n"]) + rng.uniform(0, 1, g["n"])) / g["n"])
        for a, r, z in zip(turn, reach, depths):
            way = np.array([np.cos(a), np.sin(a)])
            ahead = hull[:, :2] @ way
            edge = (-hull[:, 2] / np.where(ahead > 1e-9, ahead, np.nan))
            x, y = np.clip(middle + way * r * np.nanmin(edge), -case.HALF_WIDTH + 1000, case.HALF_WIDTH - 1000)
            rows.append((group, x, y, z))
    out = pd.DataFrame(rows, columns=["group", "x", "y", "depth"]).round(1)
    out.insert(0, "event", [f"e{first + i:03d}" for i in range(len(out))])
    out["time"] = pd.Timestamp("2030-01-01") + pd.to_timedelta(3600.0 * (first + np.arange(len(out))), unit="s")
    out["latitude"], out["longitude"] = case.to_latlon(out.x, out.y)
    return out


rng = np.random.default_rng([case.SEED, 1])
events = pd.concat([place(case.GROUPS, 0, rng).assign(use="judged"),
                    place(case.DELAY_EVENTS, 500, rng).assign(use="delays")], ignore_index=True)
where = events[["x", "y", "depth"]].to_numpy()


def largest(a, b):
    d = np.abs(a - b)
    return dict(largest_ms=1e3 * d.max(), median_ms=1e3 * np.median(d))


# Check 1: vp = 4 km/s + 0.12 /s times depth, whose times are known exactly
def even(p):
    return 4000 + 0.12 * p[..., 2]


step = np.linalg.norm(site[:, None] - where[None], axis=2)
exact = np.arccosh(1 + 0.12**2 * step**2 / (2 * even(site)[:, None] * even(where)[None])) / 0.12
refined, on_grid = first_arrivals(even, site, where, spacing=SPACING, **box)
check = dict(allowed_ms=1e3 * allowed, spacing_m=SPACING, times=int(exact.size),
             even_gradient=largest(refined, exact), even_gradient_before_refining=largest(on_grid, exact))

# The truth, and check 2: the same from a grid of half the spacing
times = {}
for wave in "PS":
    def velocity(p, wave=wave):
        return case.true_velocity(p, wave)
    times[wave], _ = first_arrivals(velocity, site, where, spacing=SPACING, **box)
    half, _ = first_arrivals(velocity, site, where, spacing=SPACING / 2, **box)
    check[f"half_spacing_{wave}"] = largest(times[wave], half)
    times[wave] = np.minimum(times[wave], half)  # the first arrival, should the two find different ways
print(json.dumps(check, indent=1))
for name in ("even_gradient", "half_spacing_P", "half_spacing_S"):
    if check[name]["largest_ms"] > check["allowed_ms"]:
        raise SystemExit(f"{name}: off by {check[name]['largest_ms']:.1f} ms, more than a tenth of the pick error")

rows, flat = [], []
flat_site = site * [1, 1, 0]
for wave in "PS":
    ratio = 1.0 if wave == "P" else 1.73
    level, _ = first_arrivals(lambda p: case.rock_vp(p[..., 2]) / ratio, flat_site, where, spacing=SPACING, **box)
    for out, t in ((rows, times[wave]), (flat, level)):
        out += [(e, s, wave, t[i, j]) for j, e in enumerate(events.event) for i, s in enumerate(stations.station)]
columns = ["event", "station", "phase", "travel_time"]
(STUDY / "results" / "solver_check.json").write_text(json.dumps(check, indent=1) + "\n")
stations.to_csv(STUDY / "results" / "stations.csv", index=False)
events.to_csv(STUDY / "results" / "events.csv", index=False)
pd.DataFrame(rows, columns=columns).round(6).to_csv(STUDY / "results" / "travel_times.csv", index=False)
pd.DataFrame(flat, columns=columns).round(6).to_csv(STUDY / "data" / "flat_times.csv", index=False)
