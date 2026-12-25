# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The picks of every run made into events, by both associators, and those of STA/LTA by Octo with
more picks asked of an event, too; the events of PhaseNet and Octo
located by Hypoinverse, with the times as picked and with the true ones. Stops if the hour without
noise does not give the larger events back.

And a check that needs no truth: the picks of each station moved together by a random time, round the
hour, and associated again. What comes out is chance, so it says how many events of the catalog may be.

Writes results/shifted.csv, and, not committed, results/catalog.parquet (each event, and which true one
it is) and results/located.parquet.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import chains  # noqa: E402
import matching  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
START = pd.Timestamp(case.START)
BASELINE = 2.5  # Mw: from here on every event has to be found without noise
picks = pd.read_parquet(RESULTS / "picks.parquet")
truth = pd.read_parquet(RESULTS / "arrivals.parquet")


def at_true_arrivals(events, rows, matched):
    """`events` with the picks of the event's own arrivals at their true times; the others stay."""
    p = events.picks[["event_id", "resource_id", "time"]].merge(rows[["event_id", "event"]], on="event_id", how="left")
    p = p.merge(matched[["resource_id", "event", "error"]], on="resource_id", how="left", suffixes=("", "_of_pick"))
    error = p.error.where((p.event != "") & (p.event == p.event_of_pick), 0.0)
    return events.replace(picks=events.picks.assign(time=(p.time - pd.to_timedelta(error, unit="s")).to_numpy()))


def shifted(p, rng):
    """The picks with those of each station later by a time of its own, round the hour."""
    by = p.station.map({s: rng.uniform(0, case.HOUR) for s in case.STATIONS.station})
    seconds = ((p.time - START).dt.total_seconds() + by) % case.HOUR
    return p.assign(time=START + pd.to_timedelta(seconds, unit="s").dt.round("us")).sort_values("time", ignore_index=True)


catalog, located, chance, spent = [], [], [], {}
for (hour, draw, picker), p in picks.groupby(["hour", "draw", "picker"], sort=False):
    arrivals = truth[(truth.hour == hour) & (truth.draw == draw)].drop(columns=["hour", "draw"])
    p = p.drop(columns=["hour", "draw", "picker"])
    matched = matching.match_picks(p, arrivals)
    moved = shifted(p, np.random.default_rng([case.SEED, 20, draw]))
    for associator, run in (chains.ASSOCIATORS | (chains.STRICTER if picker == "STA/LTA" else {})).items():
        start = time.perf_counter()
        events = run(p)
        spent[associator] = spent.get(associator, 0) + time.perf_counter() - start
        rows = matching.match_events(events, matched)
        catalog.append(rows.assign(hour=hour, draw=draw, picker=picker, associator=associator))
        if hour in ("quiet", "busy"):
            chance.append(dict(hour=hour, draw=draw, picker=picker, associator=associator, events=len(run(moved).events)))
        if hour == "quiet, clean" and (picker, associator) == ("PhaseNet", "Octo"):
            large = arrivals[arrivals.mw >= BASELINE].event.unique()
            missing, false = sorted(set(large) - set(rows.event)), int((rows.event == "").sum())
            print(f"baseline: {len(large)} events of Mw {BASELINE} or more, missing {missing}, false {false}")
            if missing or false:
                raise SystemExit("without noise the larger events do not come back")
        if hour in ("quiet", "busy") and (picker, associator) == ("PhaseNet", "Octo"):
            for times, given in (("picked", events), ("true", at_true_arrivals(events, rows, matched))):
                o = hypo.origin_table(hypo.locate(given, case.station_table(), case.velocity_model()).catalog)
                o = rows[["event_id", "event", "split"]].merge(o, on="event_id", how="left")  # (not located: empty)
                located.append(o[["event_id", "event", "split", "time", "latitude", "longitude", "depth", "horizontal_uncertainty",
                                  "depth_uncertainty"]].assign(hour=hour, draw=draw, times=times))
    print(hour, draw, picker, {k: round(v) for k, v in spent.items()}, "s so far", flush=True)
pd.concat(catalog, ignore_index=True).to_parquet(RESULTS / "catalog.parquet")
pd.DataFrame(chance).to_csv(RESULTS / "shifted.csv", index=False)
pd.concat(located, ignore_index=True).to_parquet(RESULTS / "located.parquet")
