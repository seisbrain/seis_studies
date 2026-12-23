# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The picks a user has: the true times with errors, gaps and mistakes (case.PICKS), many times over.

Writes one QuakeML file for each draw, data/picks/{judged,delays}-<draw>.xml, without origins, by
ObsPy: a file as any other program would hand it over. results/picks.csv counts what is in them.
"""

import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
from obspy.core.event import Catalog, Event, Pick, QuantityError, ResourceIdentifier, WaveformStreamID

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
folder = STUDY / "data" / "picks"
folder.mkdir(parents=True, exist_ok=True)
for old in folder.glob("*.xml"):
    old.unlink()

events = pd.read_csv(STUDY / "results" / "events.csv")
arrivals = pd.read_csv(STUDY / "results" / "travel_times.csv").merge(events, on="event")
xy = case.STATIONS.set_index("station").loc[arrivals.station]
arrivals["distance"] = np.hypot(arrivals.x - xy.x.to_numpy(), arrivals.y - xy.y.to_numpy())
rule, p_wave = case.PICKS, (arrivals.phase == "P").to_numpy()


def of(name):
    """The two numbers of a rule for each arrival, by its phase."""
    return np.array([rule[name][p] for p in arrivals.phase]).T


near, growth = of("error")
uncertainty = near + growth * arrivals.distance
near, far = of("missing")
missing = np.clip(near + (far - near) * (arrivals.distance / 60e3) ** 2, 0, 0.95)


def draw(number):
    """One draw of the picks: the table of arrivals that were picked, with their errors."""
    rng = np.random.default_rng([case.SEED, 2, number])
    n = len(arrivals)
    error = rng.normal(0, uncertainty)
    outlier = rng.uniform(size=n) < rule["outliers"]
    wrong = rng.uniform(*rule["outlier_size"], n) * rng.choice([-1, 1], n)
    late = (rng.uniform(size=n) < rule["late"]) & p_wave
    delay = rng.exponential(rule["late_mean"], n)
    out = arrivals.assign(uncertainty=uncertainty.round(3), outlier=outlier, late=late,
                          picked=(arrivals.travel_time + error + wrong * outlier + delay * late))
    return out[rng.uniform(size=n) >= missing]


def quakeml(picks, number, path):
    out = []
    for event, g in picks.groupby("event", sort=False):
        name = f"d{number:02d}-{event}"
        start = obspy.UTCDateTime(g.time.iloc[0])
        out.append(Event(resource_id=ResourceIdentifier(f"smi:local/{name}"), picks=[
            Pick(resource_id=ResourceIdentifier(f"smi:local/{name}/{r.station}/{r.phase}"), time=start + r.picked,
                 phase_hint=r.phase, waveform_id=WaveformStreamID("XX", r.station, "", "HHZ" if r.phase == "P" else "HHN"),
                 time_errors=QuantityError(uncertainty=r.uncertainty)) for r in g.itertuples()]))
    Catalog(out).write(str(path), format="QUAKEML")


counts = []
for number in range(1, case.DRAWS + 1):
    picks = draw(number)
    for use, g in picks.groupby("use"):
        quakeml(g, number, folder / f"{use}-{number:02d}.xml")
    counts.append(picks[picks.use == "judged"].assign(draw=number))
counts = pd.concat(counts)
error = (counts.picked - counts.travel_time).abs()
summary = counts.assign(error=error).groupby(["group", "phase"], sort=False).agg(
    picks=("error", "size"), median_error=("error", "median"), outliers=("outlier", "sum"), late=("late", "sum"))
summary["picks_per_event"] = summary.picks / counts.groupby(["group", "phase"], sort=False).apply(
    lambda g: g.groupby(["draw", "event"]).ngroups)
summary.round(4).reset_index().to_csv(STUDY / "results" / "picks.csv", index=False)
print(summary)
