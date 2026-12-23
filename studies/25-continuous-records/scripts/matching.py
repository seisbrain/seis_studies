# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Which pick is which true arrival, and which event of a catalog is which true one."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

NEAR = 0.5  # s: a pick this near to an arrival of its phase is that arrival


def match_picks(picks, arrivals):
    """`picks` with the `event` whose arrival they are (empty: a false pick), `error` (s, picked less
    true), `mw` and `snr`: those of the nearest arrival of the phase at the station. Of several
    picks of one arrival `first` marks the nearest; the others are neither found arrivals nor false."""
    p = picks.reset_index(drop=True)
    p["seconds"] = (pd.to_datetime(p.time) - pd.Timestamp(case.START)).dt.total_seconds()
    pairs = p[["station", "phase_hint", "seconds"]].reset_index(names="row").merge(
        arrivals.rename(columns=dict(phase="phase_hint", seconds="true")), on=["station", "phase_hint"])
    pairs["error"] = pairs.seconds - pairs.true
    pairs = pairs[pairs.error.abs() <= NEAR].sort_values("error", key=abs, kind="stable").drop_duplicates("row")
    pairs["first"] = ~pairs.duplicated(["event", "station", "phase_hint"])
    p = p.join(pairs.set_index("row")[["event", "error", "mw", "snr", "first"]])
    return p.assign(event=p.event.fillna(""), first=p["first"].eq(True))


def match_events(associated, matched):
    """One row for each event of `associated` (EventTables), made of the picks `matched` by
    match_picks: its picks, the true `event` that more than half of them belong to (empty: a false
    event), how many do, and `merged`: other true events with 5 picks or more in it (as few as
    REAL makes an event of)."""
    p = associated.picks[["event_id", "resource_id"]].merge(matched[["resource_id", "event"]], on="resource_id", validate="many_to_one")
    assert len(p) == len(associated.picks)
    rows = []
    for name, g in p.groupby("event_id", sort=False):
        counts = g.event[g.event != ""].value_counts()
        own = counts.index[0] if len(counts) and counts.iloc[0] > len(g) / 2 else ""
        rows.append((name, len(g), own, int(counts.iloc[0]) if own else 0, int((counts.drop(own, errors="ignore") >= 5).sum())))
    out = pd.DataFrame(rows, columns=["event_id", "picks", "event", "right", "merged"])
    out["split"] = (out.event != "") & out.sort_values("right", ascending=False, kind="stable").duplicated("event").reindex(out.index)
    return out


def rounded(values, edges):
    """The bin of each value, named by its edges; the last one holds its upper edge too."""
    names = [f"{a:g} to {b:g}" if np.isfinite(b) else f"over {a:g}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(np.minimum(values, np.nextafter(edges[-1], 0)), edges, labels=names, right=False)
