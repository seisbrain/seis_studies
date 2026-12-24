# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Relative relocation with HypoDD: ph2dt's catalog pairs and the correlation times that
15_relocate.py keeps, by LSQR (SVD takes 200 events at most). Writes results/hypodd_table.pkl and
results/hypodd.json."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time, warnings
import pandas as pd
import seis.locate.hypodd as hdd
from common import OUT, comcat_id, hk_model, hypodd_table, inventory, load_tables

#: The events that an earlier version of seis let run off, held by one and by two times (seis#237)
RAN_OFF = ("ci41485944", "ci41130343")

located = load_tables("tables_hypo")
kept = json.loads((OUT / "relocation_summary.json").read_text())
cc = pd.read_pickle(OUT / "dt_cc.pkl")
good = cc[cc.cc >= cc.phase.astype(str).map(kept["cc_threshold"])].drop(
    columns=["lag", "n_components"], errors="ignore"
)
assert len(good) == kept["n_cc_kept"]
dt = pd.concat([pd.read_pickle(OUT / "dt_ph2dt.pkl"), good], ignore_index=True)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    catalog = hdd.relocate(
        located, inventory(), hk_model(), differential_times=dt, solver="lsqr"
    )
seconds = time.time() - t0
for x in w:
    print("  ", type(x.message).__name__, str(x.message)[:300])
table = hypodd_table(catalog)
table.to_pickle(OUT / "hypodd_table.pkl")
new = table[table.relocated]
ids = table.event_id.map(comcat_id)
summary = dict(
    seconds=seconds,
    relocated=len(new),
    not_relocated=table.why.value_counts().to_dict(),
    clusters=int(new.cluster.nunique()),
    rms_ct_median=float(new.rms_ct.median()),
    rms_cc_median=float(new.rms_cc.median()),
    events_with_correlation_times=int(new.rms_cc.notna().sum()),
    ran_off_before={i: table.why[ids == i].iloc[0] for i in RAN_OFF},
)
(OUT / "hypodd.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
