# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog differential times from the Hypoinverse-located catalog."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import time
from seis import locate
from common import OUT, compact_times, load_tables

located = load_tables("tables_hypo")
t0 = time.time()
dt = compact_times(
    locate.catalog_differential_times(located, max_separation=5000.0, min_observations=8)
)
seconds = time.time() - t0
print(
    f"{len(dt)} catalog dt rows, {dt.groupby(['event_id_1', 'event_id_2'], observed=True).ngroups} pairs in {time.time() - t0:.1f} s"
)
print(dt.phase.value_counts().to_dict(), dt.weight.describe().round(3).to_dict())
import json

(OUT / "pairs.json").write_text(
    json.dumps(
        dict(
            rows=len(dt),
            seconds=seconds,
            pairs=dt.groupby(["event_id_1", "event_id_2"], observed=True).ngroups,
            max_separation=5000,
            min_observations=8,
        ),
        indent=2,
    )
)
dt.to_pickle(OUT / "dt_ct.pkl")
