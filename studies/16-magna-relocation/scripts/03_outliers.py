# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How many HypoDD events stand between its pairwise-distance correlation and the 0.90 limit.

Removes, one at a time, the event whose removal raises the correlation most (greedy),
using the positions and the metric of 01_relocate.py."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

STUDY = Path(__file__).resolve().parents[1]
c = pd.read_csv(STUDY / "results/catalogs.csv").set_index("event_id")
h = c[c.HypoDD_used]


def position(lon, lat, depth):
    return np.column_stack([(lon + 112.08) * 111.19 * np.cos(np.radians(40.75)),
                            (lat - 40.75) * 111.19, depth])


x = position(h.HypoDD_longitude, h.HypoDD_latitude, h.HypoDD_depth / 1000)
reference = position(h.lon, h.lat, h.dep)


def correlation(keep):
    return float(np.corrcoef(pdist(x[keep]), pdist(reference[keep]))[0, 1])


keep = np.ones(len(h), bool)
steps = [dict(removed=None, correlation=correlation(keep))]
while steps[-1]["correlation"] < 0.90:
    trials = []
    for i in np.flatnonzero(keep):
        trial = keep.copy()
        trial[i] = False
        trials.append((correlation(trial), i))
    best, i = max(trials)
    keep[i] = False
    steps.append(dict(removed=int(h.index[i]), correlation=best))
(STUDY / "results/outliers.json").write_text(json.dumps(dict(events=len(h), steps=steps), indent=1))
print(json.dumps(steps))
