# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: events at known places, and the P and S times of each at every station, in two earths.

`3d`: ttcrpy's rays, each moved to its path of least time (raytimes.py), through the structure of
case.py. Its checks are those of study 20: a model whose velocity rises evenly with depth, where
the times are known exactly; a grid of half the spacing; and other starts of a ray.
`layers`: formulas (layertimes.py) in the mean of that structure, against ttcrpy's shortest paths.
All must agree within a tenth of the smallest pick error.

Writes results/{stations,events,travel_times,given_models}.csv and results/solver_check.json.
"""

import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from ttcrpy import rgrid

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import layertimes  # noqa: E402
from raytimes import from_starts  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
SPACINGS = (2000.0, 1000.0)  # of ttcrpy's grids (m)
SAME = 1e-3  # s: a start wins if it is earlier than the coarse grid's by more
COARSE, HALF = (f"ttcrpy {s:g} m" for s in SPACINGS)
box = dict(spacings=SPACINGS, half_width=case.HALF_WIDTH, bottom=case.BOTTOM, threads=1)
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


events = pd.concat([
    place(case.JUDGED, 0, np.random.default_rng([case.JUDGED_SEED, 1])).assign(use="judged"),
    place(case.CATALOG, 500, np.random.default_rng([case.SEED, 1])).assign(use="catalog")], ignore_index=True)
where = events[["x", "y", "depth"]].to_numpy()


def largest(a, b):
    d = np.abs(a - b)
    return dict(largest_ms=1e3 * d.max(), median_ms=1e3 * np.median(d))


def even(p):
    """Check 1: vp = 4 km/s + 0.12 /s times depth, whose times are known exactly."""
    return 4000 + 0.12 * p[..., 2]


def through(job):
    """The times from each start of the rays of one station, through the even gradient or the 3D earth."""
    what, i = job
    return from_starts(even if what == "even" else lambda p: case.true_velocity(p, what), site[i:i + 1], where, **box)


jobs = [(what, i) for what in ("even", "P", "S") for i in range(len(site))]
with multiprocessing.get_context("fork").Pool(int(os.environ.get("PROCESSES", 8))) as pool:
    parts = dict(zip(jobs, pool.map(through, jobs, chunksize=1)))
found = {what: {k: np.concatenate([parts[what, i][k] for i in range(len(site))]) for k in parts[what, 0]} for what in ("even", "P", "S")}
step = np.linalg.norm(site[:, None] - where[None], axis=2)
exact = np.arccosh(1 + 0.12**2 * step**2 / (2 * even(site)[:, None] * even(where)[None])) / 0.12
check = dict(allowed_ms=1e3 * allowed, spacing_m=SPACINGS[0], times=int(exact.size), even_gradient=largest(found["even"][COARSE], exact))

# The 3D earth, and checks 2 and 3
times = {}
for wave in "PS":
    moved = {k: v for k, v in found[wave].items() if "not moved" not in k}
    times["3d", wave] = np.min(list(moved.values()), axis=0)  # the first arrival
    check[f"half_spacing_{wave}"] = largest(moved[COARSE], moved[HALF])
    check[f"starts_{wave}"] = {k: dict(earlier_than_the_coarse_grid=int((v < moved[COARSE] - SAME).sum()),
                                       latest_ms=1e3 * float((v - times["3d", wave]).max())) for k, v in moved.items()}

# The earth of layers. Check: shortest paths through cells of 100 m in the plane of source and
# receiver, for one station and all events (a shortest path is never earlier than the first arrival).
mean = dict(zip("PS", case.mean_by_depth()))
x = np.arange(0, 80_001, 100.0) / 1e3
z = np.arange(-1200, 16_001, 100.0) / 1e3
for wave in "PS":
    times["layers", wave] = layertimes.times(case.TOPS, mean[wave], site, where)
    grid = rgrid.Grid2d(x, z, n_threads=1, cell_slowness=True, method="SPM", nsnx=20, nsnz=20)
    layer = np.searchsorted(case.TOPS[1:] / 1e3, (z[:-1] + z[1:]) / 2)
    grid.set_slowness(np.tile(1e3 / mean[wave][layer], (len(x) - 1, 1)))
    s = 0
    distance = np.hypot(*(where[:, :2] - site[s, :2]).T)
    source = np.tile([0.0, site[s, 2] / 1e3], (len(where), 1))
    paths = grid.raytrace(source, np.c_[distance, where[:, 2]] / 1e3)
    check[f"layers_{wave}"] = largest(times["layers", wave][s], paths)

print(json.dumps(check, indent=1))
for name in ("even_gradient", "half_spacing_P", "half_spacing_S", "layers_P", "layers_S"):
    if check[name]["largest_ms"] > check["allowed_ms"]:
        raise SystemExit(f"{name}: off by {check[name]['largest_ms']:.1f} ms, more than a tenth of the pick error")

rows = [(earth, e, s, wave, t[i, j]) for (earth, wave), t in times.items()
        for j, e in enumerate(events.event) for i, s in enumerate(stations.station)]
(STUDY / "results" / "solver_check.json").write_text(json.dumps(check, indent=1) + "\n")
stations.to_csv(STUDY / "results" / "stations.csv", index=False)
events.to_csv(STUDY / "results" / "events.csv", index=False)
pd.DataFrame(rows, columns=["earth", "event", "station", "phase", "travel_time"]).round(6).to_csv(
    STUDY / "results" / "travel_times.csv", index=False)
models = {"true": ("", *case.mean_by_depth()), **case.first_models()}
pd.concat([pd.DataFrame(dict(model=k, depth=case.TOPS, vp=vp, vs=vs)) for k, (_, vp, vs) in models.items()]).to_csv(
    STUDY / "results" / "given_models.csv", index=False)
