# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""SCSN focal mechanisms (HASH, ComCat 'focal-mechanism' products) and the one moment tensor."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, glob
import pandas as pd
from common import OUT, ROOT

rows = []
for f in sorted(glob.glob(str(ROOT / "data/comcat_detail/*.geojson"))):
    d = json.load(open(f))
    pr = d["properties"]["products"]
    for kind in ("focal-mechanism", "moment-tensor"):
        for p in pr.get(kind, []):
            q = p["properties"]
            if "nodal-plane-1-strike" not in q:
                continue
            rows.append(
                dict(
                    comcat_id=d["id"],
                    kind=kind,
                    source=p["source"],
                    mag=d["properties"]["mag"],
                    strike=float(q["nodal-plane-1-strike"]),
                    dip=float(q["nodal-plane-1-dip"]),
                    rake=float(q["nodal-plane-1-rake"]),
                    strike_2=float(q["nodal-plane-2-strike"]),
                    dip_2=float(q["nodal-plane-2-dip"]),
                    rake_2=float(q["nodal-plane-2-rake"]),
                    review=q.get("review-status"),
                    method=q.get("beachball-type", ""),
                )
            )
fm = pd.DataFrame(rows)
print(fm.groupby(["kind", "source"]).size())
print(fm.review.value_counts())
fm.to_csv(OUT / "scsn_mechanisms.csv", index=False)
