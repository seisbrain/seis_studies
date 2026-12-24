# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The picks a user has: the true times with errors, gaps and mistakes (case.PICKS), many times over.

The errors of a draw are the same with the panel and without it, so that the two differ by the panel
alone. Writes data/picks.parquet; results/picks.csv counts what is in it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
(STUDY / "data").mkdir(exist_ok=True)
rule = case.PICKS
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
times = pd.read_csv(STUDY / "results" / "travel_times.csv")
wide = times.pivot(index=["event", "station", "phase"], columns="truth", values="travel_time").reset_index()
wide = wide.merge(events[["event", "group", "use", "time"]], on="event")
wide["uncertainty"] = wide.phase.map(rule["error"])

out = []
for draw in range(1, case.DRAWS + 1):
    rng, n = np.random.default_rng([case.SEED, 2, draw]), len(wide)
    error = rng.normal(0, wide.uncertainty)
    outlier = rng.uniform(size=n) < rule["outliers"]
    wrong = rng.uniform(*rule["outlier_size"], n) * rng.choice([-1, 1], n)
    there = rng.uniform(size=n) >= wide.phase.map(rule["missing"])
    for truth in ("panel", "solid"):
        t = wide[truth] + error + wrong * outlier
        out.append(wide.assign(draw=draw, truth=truth, outlier=outlier, time=wide.time + pd.to_timedelta(t, unit="s"))[there])
picks = pd.concat(out, ignore_index=True)
columns = ["truth", "draw", "event", "group", "use", "station", "phase", "time", "uncertainty", "outlier"]
picks[columns].to_parquet(STUDY / "data" / "picks.parquet", index=False)

judged = picks[(picks.use == "judged") & (picks.truth == "panel")]
judged = judged.assign(network=judged.station.str[0].map({"S": "surface", "U": "underground"}))  # (not the T)
counts = judged.groupby(["network", "phase"], sort=False).agg(picks=("time", "size"), outliers=("outlier", "sum"))
counts["for_each_event"] = counts.picks / (case.DRAWS * judged.event.nunique())
counts.reset_index().to_csv(STUDY / "results" / "picks.csv", index=False)
print(counts)
