# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user has: picks with errors, gaps and mistakes, and delays as correlation gives them.

For each draw, by the rules of case.PICKS and case.DELAYS: data/picks-<draw>.xml, a QuakeML file
by ObsPy without origins, and data/delays-<draw>.csv: the arrival at event 1 less that at event 2
(s), and its coefficient. Delays exist where both events have a pick that is no outlier: a window
that is half a second off holds another part of the record. results/drawn.csv counts them.
"""

import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
from obspy.core.event import Catalog, Event, Pick, QuantityError, ResourceIdentifier, WaveformStreamID
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
for old in [*(STUDY / "data").glob("picks-*.xml"), *(STUDY / "data").glob("delays-*.csv")]:
    old.unlink()

events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
arrivals = pd.read_csv(STUDY / "results" / "travel_times.csv").merge(events, on="event")
xy = case.STATIONS.set_index("station").loc[arrivals.station]
arrivals["distance"] = np.hypot(arrivals.x - xy.x.to_numpy(), arrivals.y - xy.y.to_numpy())
#: seconds from the first event's origin time
arrivals["arrival"] = (arrivals.time - events.time.min()).dt.total_seconds() + arrivals.travel_time
rule, p_wave = case.PICKS, (arrivals.phase == "P").to_numpy()
where = events.set_index("event")[["x", "y", "depth"]]
apart = pd.DataFrame(cdist(where, where), index=where.index, columns=where.index)


def of(name):
    """The two numbers of a rule for each arrival, by its phase."""
    return np.array([rule[name][p] for p in arrivals.phase]).T


near, growth = of("error")
uncertainty = near + growth * arrivals.distance
near, far = of("missing")
missing = np.clip(near + (far - near) * (arrivals.distance / 60e3) ** 2, 0, 0.95)


def draw_picks(rng):
    """The arrivals that were picked, with their errors, as in study 20."""
    n = len(arrivals)
    error = rng.normal(0, uncertainty)
    outlier = rng.uniform(size=n) < rule["outliers"]
    wrong = rng.uniform(*rule["outlier_size"], n) * rng.choice([-1, 1], n)
    late = (rng.uniform(size=n) < rule["late"]) & p_wave
    delay = rng.exponential(rule["late_mean"], n)
    out = arrivals.assign(uncertainty=uncertainty.round(3), outlier=outlier, late=late,
                          error=error + wrong * outlier + delay * late)
    return out[rng.uniform(size=n) >= missing]


def draw_delays(picks, rng):
    """The delays of all pairs of events near each other, from one error for each record."""
    size = case.DELAYS["error"]
    good = picks[~picks.outlier]
    error = rng.normal(0, good.phase.map(size) / np.sqrt(2))
    good = good.assign(measured=good.arrival + error)[["event", "station", "phase", "measured"]]
    pairs = good.merge(good, on=["station", "phase"], suffixes=("_1", "_2")).query("event_1 < event_2")
    pairs["separation"] = apart.to_numpy()[apart.index.get_indexer(pairs.event_1), apart.index.get_indexer(pairs.event_2)]
    pairs = pairs[pairs.separation < case.DELAYS["separation"]].reset_index(drop=True)
    skipped = rng.uniform(size=len(pairs)) < case.DELAYS["cycle"]
    difference = pairs.measured_1 - pairs.measured_2 + skipped * rng.choice([-1, 1], len(pairs)) * case.DELAYS["cycle_size"]
    together, far_apart = case.DELAYS["coefficient"]
    cc = together + (far_apart - together) * pairs.separation / case.DELAYS["separation"]
    return pairs.assign(difference=difference.round(6), cc=cc.round(3), skipped=skipped)


def quakeml(picks, number, path):
    out = []
    for event, g in picks.groupby("event", sort=False):
        name = f"d{number:02d}-{event}"
        start = obspy.UTCDateTime(g.time.iloc[0])
        out.append(Event(resource_id=ResourceIdentifier(f"smi:local/{name}"), picks=[
            Pick(resource_id=ResourceIdentifier(f"smi:local/{name}/{r.station}/{r.phase}"), time=start + r.travel_time + r.error,
                 phase_hint=r.phase, waveform_id=WaveformStreamID("XX", r.station, "", "HHZ" if r.phase == "P" else "HHN"),
                 time_errors=QuantityError(uncertainty=r.uncertainty)) for r in g.itertuples()]))
    Catalog(out).write(str(path), format="QUAKEML")


counts = []
for number in range(1, case.DRAWS + 1):
    rng = np.random.default_rng([case.SEED, 2, number])
    picks = draw_picks(rng)
    delays = draw_delays(picks, rng)
    quakeml(picks, number, STUDY / "data" / f"picks-{number:02d}.xml")
    delays[["event_1", "event_2", "station", "phase", "difference", "cc"]].to_csv(
        STUDY / "data" / f"delays-{number:02d}.csv", index=False)
    for phase in "PS":
        p, d = picks[picks.phase == phase], delays[delays.phase == phase]
        counts.append(dict(draw=number, phase=phase, picks=len(p), outliers=p.outlier.sum(), late=p.late.sum(),
                           delays=len(d), pairs=len(d.drop_duplicates(["event_1", "event_2"])), wrong_by_a_cycle=d.skipped.sum()))
counts = pd.DataFrame(counts)
counts.to_csv(STUDY / "results" / "drawn.csv", index=False)
print(counts.groupby("phase").mean().round(0))
