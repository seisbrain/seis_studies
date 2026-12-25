# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The triggers with raw records for the last two steps of the picking, AR-AIC and `refine`, in place of the
filtered ones that the study gives them. seis's guide on picking had it so for two days.

Writes results/raw_records.csv, one row for each draw and kind of records, and one for all draws together:
the events, right and wrong ones, and by how much (s) the P picks of the right events are earlier than the
rays: the median, the spread (half of the range that holds 68 % of them), and the share of those that are
more than 0.2 s off.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import truth  # noqa: E402
import workflow as w  # noqa: E402

INVENTORY = seis.read_inventory(str(case.WORK / "stations.xml"))
MODEL = w.user_model(case.USER_LAYERS, case.USER_VP_VS)

events, picks = [], []
for draw in range(1, case.DRAWS + 1):
    raw = seis.spool([str(p) for p in sorted((case.WORK / "records" / f"{draw:02d}").glob("swarm-*.mseed"))])
    true = truth.truth(draw)
    for records in ("filtered", "raw"):
        tables, _ = w.triggers(raw, INVENTORY, MODEL, filtered_onsets=records == "filtered")
        c = truth.matched(w.rows(tables), true)
        names = c[c.true >= 0].set_index("event_id").true
        p = tables.picks[(tables.picks["phase_hint"] == "P") & tables.picks["event_id"].isin(names.index)]
        early = (truth.ray_times(p, names, true) - p["time"].to_numpy()) / np.timedelta64(1, "s")
        for name in (str(draw), "all"):
            events.append({"draw": name, "records": records, "right": len(names), "wrong": len(c) - len(names)})
            picks.append(pd.DataFrame({"draw": name, "records": records, "early": early}))
early = pd.concat(picks).groupby(["draw", "records"]).early
table = pd.DataFrame(events).groupby(["draw", "records"]).sum().assign(
    p_picks=early.size(), early=early.median(), spread=(early.quantile(0.84) - early.quantile(0.16)) / 2,
    share_off=early.agg(lambda x: (x.abs() > 0.2).mean()))
table.round(3).to_csv(case.STUDY / "results" / "raw_records.csv")
print(table.round(3).to_string())
