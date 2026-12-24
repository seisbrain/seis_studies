# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How late a picker picks a first wave that came round the edge of the panel, in the section.

Records of the explosions below the panel (02_simulate.py) at the receivers on the surface whose first
wave goes round it, with noise of case.NOISE: standard deviation over the largest P motion that the
same receiver gets without the panel. The same noise goes on the records without the panel. The picker
is seis's FilterPicker, then `refine`, as its guide advises after a trigger. The error is the pick less
the time at which the same record begins without noise (waves.onset: 2 % of its first swing). The
receivers over the panel, its edges among them, and those beside it are counted apart.

Writes results/{picker,picker_receivers}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import rays  # noqa: E402
import seis  # noqa: E402
import waves  # noqa: E402
from seis import pick  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RATE, BEFORE = 500.0, 10.0  # samples a second, and seconds of noise before each source
#: A pick from EARLY before the onset to LATEST after it is of this wave; the first such pick counts.
EARLY, LATEST = 0.05, 0.15
START = pd.Timestamp("2030-01-01")

check = pd.read_csv(STUDY / "results" / "ray_check.csv").query("wave == 'P' and ground == 'solid' and frequency == @case.CHECK_FREQUENCY")
lead = 1e-3 * (check.onset_ms - check.ray_ms).median() * case.CHECK_FREQUENCY / case.FREQUENCY  # (negative)
band = butter(4, (1.0, 50.0), "band", fs=RATE, output="sos")
line = np.flatnonzero(np.arange(len(case.RECEIVERS)) >= (case.STATIONS.station.str[0] == "S").sum())  # the even ones
x = case.RECEIVERS[line]
to = np.c_[x, 0 * x, 0 * x]

records, kept = [], []
for n, (name, place) in enumerate((k, v) for k, v in case.SOURCES.items() if k.startswith("below")):
    at = np.array([[place[0], 0.0, place[1]]])
    ray, way = rays.first_times(case.LAYERS, "P", at, to, case.PANEL, section=True)
    solid, _ = rays.first_times(case.LAYERS, "P", at, to)
    motion, begins = {}, {}
    for ground in ("panel", "solid"):
        parts = [waves.load(f"sources {name} {part} {ground}") for part in ("xx", "zz")]
        t, up = parts[0][1], (parts[0][0] + parts[1][0])[1][line]
        begins[ground] = np.array([waves.onset(np.abs(u), t, case.FREQUENCY) for u in up])
        motion[ground] = up[:, ::int(round(1 / RATE / (t[1] - t[0])))]
    t = t[::int(round(1 / RATE / (t[1] - t[0])))]
    for i in np.flatnonzero(way[0] == "round"):
        peak = {g: np.abs(m[i][(t > r[0, i] + lead) & (t < r[0, i] - lead)]).max() for (g, m), r in zip(motion.items(), (ray, solid))}
        for draw in range(1, case.DRAWS + 1):
            rng = np.random.default_rng([case.SEED, 3, n, i, draw])
            ahead = int(BEFORE * RATE)
            noise = sosfiltfilt(band, rng.normal(size=ahead + len(t) + 1000))[500:-500]
            noise *= peak["solid"] / noise.std()
            for level in case.NOISE:
                for ground, r in (("panel", ray), ("solid", solid)):
                    code = f"R{len(kept):05d}"
                    data = level * noise + np.r_[np.zeros(ahead), motion[ground][i]]
                    records.append(seis.Patch.from_timeseries(data, start=START, step=1 / RATE, channel=f"XX.{code}..HHZ"))
                    kept.append(dict(station=code, source=name, x=x[i], draw=draw, noise=level, ground=ground, onset=begins[ground][i],
                                     place="over" if abs(x[i]) <= case.PANEL["half_x"] else "beside", by_ray=r[0, i] + lead,
                                     late_by_panel=ray[0, i] - solid[0, i], weaker=peak["solid"] / peak["panel"]))
kept = pd.DataFrame(kept)
spool = seis.spool(records)
triggers = pick.filterpicker(spool)
found = {"FilterPicker": triggers, "FilterPicker, refined": pick.refine(spool, triggers)}
rows = []
for picker, picks in found.items():
    p = picks[["station", "time"]].merge(kept[["station", "onset"]], on="station")
    p["error"] = (p.time - START).dt.total_seconds() - BEFORE + t[0] - p.onset
    first = p[p.error.between(-EARLY, LATEST)].sort_values("error").groupby("station").error.first()
    rows.append(kept.assign(picker=picker, error_ms=1e3 * kept.station.map(first)))
table = pd.concat(rows, ignore_index=True)


def one(g):
    ok = g.error_ms.dropna()
    return pd.Series(dict(records=len(g), picked=len(ok), picked_share=len(ok) / len(g), median_ms=ok.median(),
                          earliest_tenth_ms=ok.quantile(0.1), latest_tenth_ms=ok.quantile(0.9)))


by = ["picker", "place", "noise", "ground"]
table.groupby(by, sort=False)[table.columns.tolist()].apply(one).round(4).reset_index().to_csv(STUDY / "results" / "picker.csv", index=False)
each = table.groupby([*by, "source", "x"], sort=False)[table.columns.tolist()].apply(one).reset_index()
each = each.merge(kept.groupby(["source", "x"])[["late_by_panel", "weaker"]].first().reset_index(), on=["source", "x"])
each["late_by_panel_ms"] = 1e3 * each.pop("late_by_panel")
each.round(4).to_csv(STUDY / "results" / "picker_receivers.csv", index=False)
print((1e3 * (kept.onset - kept.by_ray)).describe())  # (the records' beginnings against those of the rays)
print(pd.read_csv(STUDY / "results" / "picker.csv").to_string())
