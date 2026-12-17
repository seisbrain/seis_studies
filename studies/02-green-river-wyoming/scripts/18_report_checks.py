# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Numbers of the report that no earlier script wrote out.

Added after the run, so every number on the page comes from a committed script.
It reads results of 13_source.py and 15_polarity_mechanisms.py and writes
results/report_checks.json:

- spectral Mw against UUSS ML, per fit (13_source.py only compared with seis ML);
- how many of the 60 HASH mechanisms (gaps 180/90 deg) have an azimuthal gap
  within HASH's default of 90 deg. The takeoff gaps were not kept, so this is an
  upper bound on the events the default gaps (90/60 deg) would accept.
"""

import json
import pickle
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import pandas as pd
from common import OUT

src = pickle.load(open(OUT / "source.pkl", "rb"))
ml = pd.read_csv(OUT / "ml_seis.csv", index_col="event_id")
res = {"mw_minus_uu_ml": {}}
for name, p in src["params"].items():
    d = (p.mw - ml.uu_ml.reindex(p.index)).dropna()
    res["mw_minus_uu_ml"][name] = {"n": int(len(d)), "median": round(float(d.median()), 2), "std": round(float(d.std()), 2)}
h = pickle.load(open(OUT / "polarity_mechanisms.pkl", "rb"))["hash"]
res["hash_default_gaps"] = {"mechanisms": int(len(h)), "azimuthal_gap_le_90": int((h.azimuthal_gap <= 90).sum()),
                            "azimuthal_gap_median": round(float(h.azimuthal_gap.median()), 0)}
(OUT / "report_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
