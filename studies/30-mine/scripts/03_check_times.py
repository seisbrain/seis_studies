# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The checks of the simulated waves, and of the times of rays.py against them.

Onset of a record: when its motion first passes ONSET of its first swing. A pulse begins before its
peak, so a wave that keeps the pulse's shape has its onset a fixed time before its ray's time; that time
is the median over the records without the panel. What is left is the difference between waves and rays.
If one is LIMIT or more, the smallest error of the picks, the study stops: its locations hang on the times.

Two simulations of a source again, with smaller elements and with edges further away, must agree with the
first within SAME of its largest motion (root mean square over that of the record, for each receiver).

Writes results/{ray_check,ray_check_summary,ray_check_pulse,wave_check}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import rays  # noqa: E402
import waves  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
ONSET, LIMIT, SAME = 0.02, 1e3 * min(case.PICKS["error"].values()), 0.02
FAINT = 0.002  # of the largest motion: weaker is not a wave


def onsets(name, frequency):
    """The time (s) of the first wave at each receiver, on the pulse's own clock."""
    motion, t = waves.load(name)
    size = np.sqrt((motion**2).sum(0))
    out = []
    for a in size:
        first = np.argmax(a > FAINT * a.max())
        swing = a[first:first + int(1 / frequency / (t[1] - t[0]))].max()
        out.append(t[np.argmax(a > ONSET * swing)])
    return np.array(out)


def flat(points):
    p = np.atleast_2d(points)
    return np.c_[p[:, 0], 0 * p[:, 0], p[:, 1]]


rows = []
runs = [(e, w, p, "", case.CHECK_FREQUENCY) for e in case.CHECKED for w in "PS" for p in ("panel", "solid")]
runs += [(e, "P", p, ", twice the frequency", 2 * case.CHECK_FREQUENCY) for e, p in (("beside", "panel"), ("away", "solid"))]
for event, wave, ground, more, frequency in runs:
    at, to = flat(case.CHECKED[event]), flat(waves.NEAR)
    t, way = rays.first_times(case.LAYERS, wave, at, to, case.PANEL if ground == "panel" else None, section=True)
    solid, _ = rays.first_times(case.LAYERS, wave, at, to)
    rows.append(pd.DataFrame(dict(
        event=event, wave=wave, ground=ground, frequency=frequency, x=waves.NEAR[:, 0], depth=waves.NEAR[:, 1], way=way[0],
        ray_ms=1e3 * t[0], late_by_panel_ms=1e3 * (t - solid)[0], onset_ms=1e3 * onsets(f"times {event} {wave} {ground}{more}", frequency))))
table = pd.concat(rows, ignore_index=True)
raw = table.onset_ms - table.ray_ms
lead = raw[(table.ground == "solid") & (table.frequency == case.CHECK_FREQUENCY)].groupby(table.wave).median()
# (a pulse of twice the frequency begins half as long before its peak)
table["difference_ms"] = raw - table.wave.map(lead) * case.CHECK_FREQUENCY / table.frequency
table.round(3).to_csv(STUDY / "results" / "ray_check.csv", index=False)
table["size"] = table.difference_ms.abs()
table["round_edge"] = table.way == "round"
twice = table[table.frequency > case.CHECK_FREQUENCY].merge(
    table[table.frequency == case.CHECK_FREQUENCY], on=["event", "wave", "ground", "x", "depth", "way"], suffixes=("_twice", "_once"))
twice[["event", "ground", "x", "depth", "way", "difference_ms_once", "difference_ms_twice"]].round(3).to_csv(
    STUDY / "results" / "ray_check_pulse.csv", index=False)
print(twice.groupby("event")[["size_once", "size_twice"]].max())
worst = table.loc[table.groupby(["wave", "ground", "frequency", "round_edge"])["size"].idxmax()]
number = table.groupby(["wave", "ground", "frequency", "round_edge"])["size"].agg(["size", "median"]).reset_index()
summary = number.rename(columns={"size": "records", "median": "median_ms"}).merge(
    worst[["wave", "ground", "frequency", "round_edge", "event", "x", "depth", "difference_ms", "late_by_panel_ms"]])
summary.round(3).to_csv(STUDY / "results" / "ray_check_summary.csv", index=False)
print(summary.round(2).to_string())
print(table[table.event == "beside"].query("wave == 'P' and round_edge")[["frequency", "x", "difference_ms"]].round(2).to_string())

rows = []
for ground in ("panel", "solid"):
    first, t = waves.load(f"sources below 40 zz {ground}")
    for change in ("smaller elements", "wider"):
        again, t2 = waves.load(f"sources below 40 zz {ground}, {change}")
        assert np.allclose(t, t2)
        off = np.sqrt(((again - first) ** 2).sum((0, 2)) / (first**2).sum((0, 2)))
        rows.append(dict(ground=ground, change=change, receivers=len(off), median=np.median(off), largest=off.max(),
                         at_x=case.RECEIVERS[off.argmax()]))
checks = pd.DataFrame(rows)
checks.round(5).to_csv(STUDY / "results" / "wave_check.csv", index=False)
print(checks.to_string())
if table["size"].max() >= LIMIT:
    raise SystemExit(f"the rays are {table['size'].max():.1f} ms off the waves, more than the smallest error of the picks")
if checks.largest.max() > SAME:
    raise SystemExit("the simulations change with their elements or edges by more than 2 %")
