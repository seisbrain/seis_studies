# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The picks a user has: the true times with errors, gaps and mistakes (case.PICKS), many times over.

Writes a table for each earth and draw, data/picks/<earth>-<draw>.csv, with the columns that seis's
guide asks for: event_id, network, station, phase_hint, time, uncertainty. Both earths get the same
errors, gaps and mistakes. data/picks/<earth>-random-<draw>.csv has the same picks with their random
errors alone, none wrong or late, to compare the original program with (40_velest.py).
results/picks.csv counts what is in them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
folder = STUDY / "data" / "picks"
folder.mkdir(parents=True, exist_ok=True)
for old in folder.glob("*.csv"):
    old.unlink()

events = pd.read_csv(STUDY / "results" / "events.csv")
arrivals = pd.read_csv(STUDY / "results" / "travel_times.csv").pivot(
    index=["event", "station", "phase"], columns="earth", values="travel_time").reset_index().merge(events, on="event")
xy = case.STATIONS.set_index("station").loc[arrivals.station]
arrivals["distance"] = np.hypot(arrivals.x - xy.x.to_numpy(), arrivals.y - xy.y.to_numpy())
rule = case.PICKS


def of(name):
    """The numbers of a rule for each arrival, by its phase."""
    return np.array([rule[name][p] for p in arrivals.phase]).T


near, growth = of("error")
uncertainty = near + growth * arrivals.distance
near, far = of("missing")
missing = np.clip(near + (far - near) * (arrivals.distance / 60e3) ** 2, 0, 0.95)


def draw(number):
    """One draw: the arrivals that were picked, with the error of each pick."""
    rng = np.random.default_rng([case.SEED, 2, number])
    n = len(arrivals)
    error = rng.normal(0, uncertainty)
    outlier = rng.uniform(size=n) < rule["outliers"]
    wrong = rng.uniform(*rule["outlier_size"], n) * rng.choice([-1, 1], n)
    late = rng.uniform(size=n) < of("late")
    delay = rng.exponential(of("late_mean"))
    out = arrivals.assign(uncertainty=uncertainty.round(3), outlier=outlier, late=late,
                          random=error, error=error + wrong * outlier + delay * late)
    return out[rng.uniform(size=n) >= missing]


counts = []
for number in range(1, case.DRAWS + 1):
    picks = draw(number)
    for earth in ("layers", "3d"):
        for name, error in ((earth, picks.error), (f"{earth}-random", picks.random)):
            time = pd.to_datetime(picks.time) + pd.to_timedelta(picks[earth] + error, unit="s")
            pd.DataFrame(dict(event_id=picks.event, network="XX", station=picks.station, phase_hint=picks.phase, time=time.dt.round("us"),
                              uncertainty=picks.uncertainty)).to_csv(folder / f"{name}-{number:02d}.csv", index=False)
    counts.append(picks.assign(draw=number))
counts = pd.concat(counts)
by = ["use", "group", "phase"]
summary = counts.assign(size=counts.error.abs()).groupby(by, sort=False).agg(
    picks=("size", "size"), median_error=("size", "median"), outliers=("outlier", "sum"), late=("late", "sum"))
summary["picks_per_event"] = summary.picks / counts.groupby(by, sort=False).apply(lambda g: g.groupby(["draw", "event"]).ngroups)
summary.round(4).reset_index().to_csv(STUDY / "results" / "picks.csv", index=False)
print(summary)
