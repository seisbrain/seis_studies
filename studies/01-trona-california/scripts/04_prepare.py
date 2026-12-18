# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Clean the SCEDC tables for location: earthquakes only, picks at stations in the
inventory, one pick per event, station and phase (first), no 'rejected' picks."""

import pandas as pd
from seis import core
from seis.core import select
import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
from common import NAMES, OUT, inventory, load_tables, save_tables

t = load_tables("tables_scedc")
inv = inventory()
ch = core.channel_table(inv)
eq = set(t.events.query("event_type == 'earthquake'").event_id)
p = t.picks[t.picks.event_id.isin(eq)]
print(
    "picks of earthquakes:",
    len(p),
    "| status:",
    p.evaluation_status.value_counts().to_dict(),
)
kind = pd.Series(select.phase_kind(p.phase_hint), index=p.index)
miss = select.missing_stations(p, ch)
p = p[
    (p.evaluation_status != "rejected")
    & (kind != "")
    & ~(p.network + "." + p.station).isin(miss)
]
kind = kind[p.index]
dup = (
    p.assign(kind=kind)
    .sort_values("time")
    .duplicated(["event_id", "network", "station", "kind"])
)
print("repeated station+phase picks dropped:", int(dup.sum()))
p = p[~dup.reindex(p.index)]
keep_ids = set(p.resource_id)
a = t.arrivals[t.arrivals.pick_id.isin(keep_ids) & t.arrivals.event_id.isin(eq)]
clean = core.EventTables(
    events=t.events[t.events.event_id.isin(eq)],
    origins=t.origins[t.origins.event_id.isin(eq)],
    picks=p,
    arrivals=a,
    magnitudes=t.magnitudes[t.magnitudes.event_id.isin(eq)],
)
print({n: len(getattr(clean, n)) for n in NAMES})
save_tables(clean, "tables_clean")
import json

(OUT / "cleaning.json").write_text(
    json.dumps(
        {
            "events": len(clean.events),
            "picks": len(clean.picks),
            "duplicates": int(dup.sum()),
        },
        indent=2,
    )
)
