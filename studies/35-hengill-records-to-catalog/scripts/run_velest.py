# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""VELEST on tables of events and picks, run as seis's own oracle test runs it (tests/velocity/velocity_helpers.py in
seis, from which this is taken); stations get names of four letters, as its files have no room for more."""

import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from seis.test.reference._programs import run_program


def _degrees(value, width, letters):
    return f"{abs(value):{width}.4f}{letters[int(value < 0)]}"


def velest(events, picks, places, start, *, iterations=20, vthet=1.0, stathet=0.1):
    """The layers, delays and hypocentres of VELEST from the model `start`, with its usual damping. The last station
    of `places` is the one whose P delay is 0."""
    names = {s: f"S{k:03d}" for k, s in enumerate(places.station)}
    control = [
        "earthquakes", f"{places.latitude.mean():.3f} {-places.longitude.mean():.3f} 0 0.0 0 0.0 0",
        f"{len(events)} 0 0.0", "0 0", "500.0 0 0.0 0.2 5.0 0", "2 1.0 1.75 2", f"0.01 0.01 0.01 {vthet} {stathet}",
        "1 0 0 1 1", "1 1 1 0", "0 0 0 0 0 0 0", f"0.0001 {iterations} 1", "model.mod", "stations.sta", *[""] * 5,
        "events.cnv", "", "main.out", "", "final.cnv", "stations.out", *[""] * 8]
    model = ["start"]
    for v in ("vp", "vs"):
        model.append(f"{len(start):2d}")
        top = start["depth_min"].to_numpy() / 1000.0
        top[0] = -3.0  # the first layer has to begin above the stations
        model += [f"{speed:5.2f}     {z:7.2f}  {1.0:7.3f}" for speed, z in zip(start[v] / 1000.0, top, strict=True)]
    stations = ["(a4,f7.4,a1,1x,f8.4,a1,1x,i4,1x,i1,1x,i3,1x,f5.2,2x,f5.2,3x,i1)"]
    for i, p in enumerate(places.itertuples(), 1):
        stations.append(f"{names[p.station]}{_degrees(p.latitude, 7, 'NS')} {_degrees(p.longitude, 8, 'EW')} "
                        f"{round(p.elevation):4d} 1 {i:3d} {0.0:5.2f}  {0.0:5.2f}   1")
    stations.append("")
    lines, groups = [], dict(list(picks.groupby("event_id", sort=False)))
    for o in events.itertuples():
        second = o.time.floor("10ms")  # its clock has hundredths of a second
        clock = f"{second:%y%m%d %H%M} {second.second + second.microsecond / 1e6:5.2f}"
        lines.append(f"{clock} {_degrees(o.latitude, 7, 'NS')} {_degrees(o.longitude, 8, 'EW')}{o.depth / 1000.0:7.2f}{1.0:7.2f} 0")
        mine = groups[o.event_id]
        times = (mine.time - second).dt.total_seconds()
        items = [f"{names[s]}{p[0]}0{t:6.2f}" for s, p, t in zip(mine.station, mine.phase_hint, times, strict=True)]
        lines += ["".join(items[i: i + 6]) for i in range(0, len(items), 6)] + [""]
    with tempfile.TemporaryDirectory() as cwd:
        for name, text in (("velest.cmn", control), ("model.mod", model), ("stations.sta", stations), ("events.cnv", lines)):
            Path(cwd, name).write_text("\n".join(text) + "\n")
        run_program("velest", cwd=cwd)
        main, final = (Path(cwd, name).read_text(errors="replace") for name in ("main.out", "final.cnv"))
    number = r" +(-?\d+\.\d+)"
    layers = [re.findall(f"^{number}{number}{number} *$", block, re.MULTILINE)[: len(start)]
              for block in re.split(r"Velocity model +[12]\n", main)[-2:]]
    corrections = [re.findall(f"(\\S+){number}{number}", block)[: len(places)]
                   for block in re.split(r"stn  [ps]tcor  \S+ *\n", main)[-2:]]
    back = {short: s for s, short in names.items()}
    delays = {name: pd.Series({back[s]: float(delay) for s, delay, _ in of})
              for name, of in zip(("p_delay", "s_delay"), corrections, strict=True)}
    depth = re.findall(f"^[\\d .]+[NS][\\d .]+[EW]{number}", final, re.MULTILINE)
    return SimpleNamespace(vp=1000.0 * np.array([v for v, *_ in layers[0]], dtype=float),
                           vs=1000.0 * np.array([v for v, *_ in layers[1]], dtype=float),
                           delays=pd.DataFrame(delays), depth=1000.0 * np.array(depth, dtype=float), main=main)
