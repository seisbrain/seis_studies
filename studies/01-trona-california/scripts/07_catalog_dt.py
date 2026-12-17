# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog differential times from the Hypoinverse-located catalog."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import time
from seis import locate
from common import *

located = load_tables("tables_hypo")
t0 = time.time()
dt = locate.catalog_differential_times(located, max_separation=5000.0, min_links=8)
print(f"{len(dt)} catalog dt rows, {dt.groupby(['event_id_1','event_id_2']).ngroups} pairs in {time.time()-t0:.1f} s")
print(dt.phase.value_counts().to_dict(), dt.weight.describe().round(3).to_dict())
dt.to_pickle(OUT / "dt_ct.pkl")
