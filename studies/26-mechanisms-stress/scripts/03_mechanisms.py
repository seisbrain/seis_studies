# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The mechanisms of every draw: HASH with 12 and 30 stations, from polarities and with S/P ratios
too, and ISOLA's moment tensors of the 20 largest events with 12 stations.

Writes results/mechanisms.parquet and results/tensors.parquet (not committed), one row for each
mechanism found, and results/measured.csv, what the polarities of each draw were like.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
found, tensors, measured = [], [], []
seconds = dict.fromkeys(("polarities", "ratios", "store", *user.TENSOR_WAYS), 0.0)


def timed(name, function, *args, **options):
    t = time.time()
    out = function(*args, **options)
    seconds[name] += time.time() - t
    return out


green = timed("store", user.store)
for draw in range(1, case.DRAWS + 1):
    events = truth.events(draw)
    picks, located = truth.measured(draw, truth.arrivals(events)), truth.located(draw, events)
    read = picks[picks.polarity != 0]
    measured.append(dict(draw=draw, polarities=len(read), waves=len(picks), wrong=int((read.polarity != np.sign(read.p)).sum()),
                         reversed_station=truth.reversed_station(draw)))
    for n in case.NETWORKS:
        seen = picks[picks.station.isin(case.STATIONS.station[:n])]
        for way, use in (("polarities", False), ("ratios", True)):
            found.append(timed(way, user.mechanisms, located, seen, use_ratios=use).assign(draw=draw, stations=n, way=way))
    if draw <= case.TENSOR_DRAWS:
        large = events.mw.notna()
        records = np.load(STUDY / "data" / f"records-{draw}.npz")["records"]
        for way, options in user.TENSOR_WAYS.items():
            tensors.append(timed(way, user.tensors, located[large], records, events.time[large], green, **options).assign(draw=draw, stations=12, way=way))
    print("draw", draw, {k: round(v, 1) for k, v in seconds.items()}, flush=True)

pd.concat(found, ignore_index=True).to_parquet(RESULTS / "mechanisms.parquet")
pd.concat(tensors, ignore_index=True).to_parquet(RESULTS / "tensors.parquet")
pd.DataFrame(measured).to_csv(RESULTS / "measured.csv", index=False)
