# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Differential-time counts per relocation program, as 15_relocate.py builds them.

Added after the run, to back the counts on the page with a results file. It
repeats the selection of 15_relocate.py without relocating and writes
results/dt_counts.json.
"""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import pandas as pd
from common import OUT

cc = pd.read_pickle(OUT / "dt_cc.pkl")
null = pd.read_pickle(OUT / "dt_cc_null.pkl")
thr = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(thr)]
key = ["event_id_1", "event_id_2", "network", "station", "phase"]
ct = pd.read_pickle(OUT / "dt_ct.pkl")[key]
dup = ct.set_index(key).index.isin(good.set_index(key).index)
ph2dt = pd.read_pickle(OUT / "dt_ph2dt.pkl")
res = {
    "catalog_dt_rows": len(ct),
    "cc_kept": len(good),
    "growclust": {
        "catalog": int((~dup).sum()),
        "cc": len(good),
        "note": "catalog rows that have a kept cc row are dropped",
    },
    "hypodd": {"catalog_ph2dt": len(ph2dt), "cc": len(good)},
}
json.dump(res, open(OUT / "dt_counts.json", "w"), indent=1)
print(json.dumps(res, indent=1))
