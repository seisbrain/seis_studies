# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""HypoDD: ph2dt pair selection and catalog-only relocation."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import time, warnings
import seis.locate.hypodd as hdd
from common import OUT, hk_model, inventory, load_tables

located = load_tables("tables_hypo")
inv = inventory()
model = hk_model()
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    dt = hdd.ph2dt_differential_times(located, inv)
print(
    f"ph2dt: {len(dt)} rows, {dt.groupby(['event_id_1', 'event_id_2']).ngroups} pairs, {time.time() - t0:.1f} s"
)
for x in w:
    print(type(x.message).__name__, str(x.message)[:300])
import json

(OUT / "ph2dt.json").write_text(
    json.dumps(
        dict(rows=len(dt), pairs=dt.groupby(["event_id_1", "event_id_2"]).ngroups),
        indent=2,
    )
)
dt.to_pickle(OUT / "dt_ph2dt.pkl")
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    tab = hdd.relocate_tables(located, inv, model, differential_times=dt, solver="lsqr")
print(f"hypoDD: {time.time() - t0:.1f} s")
for x in w:
    print(type(x.message).__name__, str(x.message)[:300])
print(tab.columns.tolist())
print(tab.relocated.sum(), "relocated")
print(tab.status.value_counts())
print(tab.attrs.get("selection"))
tab.to_pickle(OUT / "hypodd_ct_table.pkl")
(OUT / "hypodd_ct.json").write_text(
    json.dumps(
        dict(
            relocated=int(tab.relocated.sum()),
            status=tab.status.value_counts().to_dict(),
        ),
        indent=2,
    )
)
