# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Completeness and b-value on magnitude bins in whole tenths.

Added after the run. 05_catalog_summary.py built its bins with floating-point
steps, so its Mc came out as 3.1500000000000012 and the b-value cut at
3.1000000000000014 left out the magnitudes of exactly 3.1. This repeats the
same method (maximum curvature + 0.2, Aki-Utsu b with the half-bin
correction) on the same events, with magnitudes as integer tenths, and writes
results/completeness.json.
"""

import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import pandas as pd
from common import DATA, DETAIL_START, OUT

c = pd.read_csv(DATA / "comcat" / "comcat.csv", parse_dates=["time"])
c["time"] = c["time"].dt.tz_localize(None)
eq = c[~c.type.isin(["explosion", "quarry blast", "mining explosion"])]
res = {"method": "Mc = most frequent magnitude (tenths) + 0.2; b = log10(e) / (mean(M >= Mc) - (Mc - 0.05))"}
for name, sub in (("all", eq), ("since_2018_08", eq[eq.time >= DETAIL_START])):
    tenths = np.rint(sub.mag.to_numpy() * 10).astype(int)
    values, counts = np.unique(tenths, return_counts=True)
    mc = int(values[np.argmax(counts)]) + 2
    above = tenths[tenths >= mc]
    b = np.log10(np.e) / (above.mean() / 10 - (mc - 0.5) / 10)
    res[name] = {"mc": mc / 10, "b": round(float(b), 2), "b_err": round(float(b / np.sqrt(len(above))), 2), "n_above": int(len(above))}
(OUT / "completeness.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
