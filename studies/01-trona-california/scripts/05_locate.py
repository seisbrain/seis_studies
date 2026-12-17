# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Absolute location with Hypoinverse (seis.locate.hypoinverse) in the SCSN
Hadley-Kanamori model, starting from the SCSN origins."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import time, warnings
import numpy as np, pandas as pd
import seis.locate.hypoinverse as hypo
from common import *

t = load_tables("tables_clean")
inv = inventory(); model = hk_model()
print(hypo.DEFAULTS)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    located = hypo.locate(t, inv, model)
print(f"hypo.locate: {len(t.events)} events in {time.time()-t0:.1f} s")
for x in w:
    print(type(x.message).__name__, str(x.message)[:300])
save_tables(located, "tables_hypo")
tab = hypo.origin_table(located)
tab.to_pickle(OUT / "hypo_origin_table.pkl")
pref = tab.query("preferred")
print(pref.method_id.str.rsplit("/", n=1).str[-1].value_counts())
print(pref.quality.value_counts().sort_index(), pref.remark.value_counts())
