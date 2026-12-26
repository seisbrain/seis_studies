# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Relative relocation with HypoDD: ph2dt's catalog pairs and the correlation times that
15_relocate.py keeps, by LSQR (SVD takes 200 events at most). Writes results/hypodd_table.pkl and
results/hypodd.json."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time
import pandas as pd
import seis.locate.hypodd as hdd
from common import OUT, comcat_id, hk_model, hypodd_table, inventory, load_tables

located = load_tables("tables_hypo")
kept = json.loads((OUT / "relocation_summary.json").read_text())
cc = pd.read_pickle(OUT / "dt_cc.pkl")
good = cc[cc.cc >= cc.phase.astype(str).map(kept["cc_threshold"])].drop(
    columns=["lag", "n_components"], errors="ignore"
)
assert len(good) == kept["n_cc_kept"]
dt = pd.concat([pd.read_pickle(OUT / "dt_ph2dt.pkl"), good], ignore_index=True)
t0 = time.time()
catalog = hdd.relocate(located, inventory(), hk_model(), differential_times=dt, solver="lsqr").catalog
seconds = time.time() - t0
table = hypodd_table(catalog)
table.to_pickle(OUT / "hypodd_table.pkl")
new = table[table.relocated]
left_out = table[~table.relocated]
summary = dict(
    seconds=seconds,
    relocated=len(new),
    not_relocated=table.why.value_counts().to_dict(),
    clusters=int(new.cluster.nunique()),
    rms_ct_median=float(new.rms_ct.median()),
    rms_cc_median=float(new.rms_cc.median()),
    events_with_correlation_times=int(new.rms_cc.notna().sum()),
    reasons=dict(zip(left_out.event_id.map(comcat_id), left_out.why)),
)
(OUT / "hypodd.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
