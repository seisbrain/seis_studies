# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Which records the classic pickers need: how many of the operator's picks have one of each recipe of case.py near,
over both days, and how much later that one is. The comparison on pieces of these days, because of which the guide of
seis.pick changed, is repeated here on the whole days.

Writes results/recipes.csv: only counts, medians and spreads over many picks."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
from case import DAYS, RECIPES  # noqa: E402

FAR, NEAR = 0.5, 0.1  # s


def later(theirs, ours):
    """How much later (s) than each of the operator's picks the nearest of ours at its station is, where one is within FAR."""
    ours = ours.assign(ours=ours.time)[["station", "time", "ours"]].sort_values("time")
    pairs = pd.merge_asof(theirs[["station", "time"]].sort_values("time"), ours, on="time", by="station",
                          direction="nearest", tolerance=pd.Timedelta(FAR, "s"))
    return (pairs.ours - pairs.time).dt.total_seconds()


operator = {}
for day in DAYS:
    picks = r.operator(day).picks
    operator[day] = picks[picks.station.isin([f.split(".")[1] for f in r.files(day)])]
rows = []
for recipe in RECIPES:
    for phase in "PS":
        late = pd.concat([later(*(t[t.phase_hint.str[0] == phase] for t in (operator[day], r.picks(day, recipe)))) for day in DAYS])
        near = late.dropna()
        rows.append({"recipe": recipe, "phase": phase, "picks_of_the_operator": len(late), "within_0.5_s": len(near),
                     "within_0.1_s": int((near.abs() <= NEAR).sum()), "median_s": near.median(),
                     "spread_s": (near.quantile(0.84) - near.quantile(0.16)) / 2})
r.write(pd.DataFrame(rows), "recipes", 3)
