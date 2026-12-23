# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The picks of every run made into events, by both associators; the events of PhaseNet and Octo
located by Hypoinverse. Stops if the hour without noise does not give the larger events back.

Writes, not committed, results/catalog.parquet (each event, and which true one it is) and
results/located.parquet.
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import chains  # noqa: E402
import matching  # noqa: E402
import records  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
BASELINE = 2.5  # Mw: from here on every event has to be found without noise
picks = pd.read_parquet(RESULTS / "picks.parquet")
truth = pd.read_parquet(RESULTS / "arrivals.parquet")

catalog, located, spent = [], [], {}
for (hour, draw, picker), p in picks.groupby(["hour", "draw", "picker"], sort=False):
    arrivals = truth[(truth.hour == hour) & (truth.draw == draw)].drop(columns=["hour", "draw"])
    for associator, run in chains.ASSOCIATORS.items():
        start = time.perf_counter()
        events = run(p.drop(columns=["hour", "draw", "picker"]))
        spent[associator] = spent.get(associator, 0) + time.perf_counter() - start
        rows = matching.match_events(events, arrivals)
        catalog.append(rows.assign(hour=hour, draw=draw, picker=picker, associator=associator))
        if hour == "quiet, clean" and (picker, associator) == ("PhaseNet", "Octo"):
            large = arrivals[arrivals.mw >= BASELINE].event.unique()
            missing, false = sorted(set(large) - set(rows.event)), int((rows.event == "").sum())
            print(f"baseline: {len(large)} events of Mw {BASELINE} or more, missing {missing}, false {false}")
            if missing or false:
                raise SystemExit("without noise the larger events do not come back")
        if hour in ("quiet", "busy") and (picker, associator) == ("PhaseNet", "Octo"):
            o = hypo.locate(events, case.station_table(), case.velocity_model()).origins
            o = o[o.preferred].merge(rows[["event_id", "event", "split"]], on="event_id")
            located.append(o[["event_id", "event", "split", "time", "latitude", "longitude", "depth", "horizontal_uncertainty",
                              "depth_uncertainty"]].assign(hour=hour, draw=draw))
    print(hour, draw, picker, {k: round(v) for k, v in spent.items()}, "s so far", flush=True)
pd.concat(catalog, ignore_index=True).to_parquet(RESULTS / "catalog.parquet")
pd.concat(located, ignore_index=True).to_parquet(RESULTS / "located.parquet")
