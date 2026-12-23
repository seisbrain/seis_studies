# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How strong the scattered waves are, from real records: the La Habra earthquakes of study 19.

Three ratios of energy (2 to 15 Hz, three components, without the noise's) say how a record goes on
after its waves: 1 to 3 s after P over the first second; 2 to 10 s after S over the first 2 s; 10 to 18 s
over 2 to 10 s. They are measured in the real records, at the analysts' picks, and in made-up ones for
a grid of strengths and decays. The pair with the nearest medians goes into case.py by hand (SCATTER,
SCATTER_DECAY). No picker is asked. Writes results/scatter.csv, and prints the spread between stations.
"""

import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import records  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RATIOS = ["after_P", "after_S", "late"]


def ratios(motion, rate, p, s, before=None):
    """The three ratios of a record, NaN where the noise is too strong or S too near.
    `p` and `s`: seconds from its start; `before`: a window of noise alone (s)."""
    band = butter(4, (2.0, 15.0), "bandpass", fs=rate, output="sos")
    power = (sosfiltfilt(band, motion) ** 2).sum(0)

    def energy(a, b):
        return power[round(a * rate) : round(b * rate)].sum() / rate

    level = energy(*before) / (before[1] - before[0]) if before else 0.0
    out = []
    for (a, b), (c, d) in (((p + 1, p + 3), (p - 0.1, p + 1)), ((s + 2, s + 10), (s - 0.1, s + 2)), ((s + 10, s + 18), (s + 2, s + 10))):
        x, y = energy(a, b), energy(c, d)
        good = x > 3 * level * (b - a) and y > 3 * level * (d - c)
        out.append((x - level * (b - a)) / (y - level * (d - c)) if good else np.nan)
    if s - p < 3.5:
        out[0] = np.nan
    return out


def real():
    folder = STUDY / "data" / "lahabra"
    waves = obspy.read(str(folder / "waveforms.mseed"))
    catalog = obspy.read_events(str(folder / "scsn_events.xml"))
    times = np.array([(e.preferred_origin() or e.origins[0]).time.timestamp for e in catalog])
    rows = []
    for i, e in enumerate(catalog):
        others = np.delete(times, i) - times[i]
        size = (e.preferred_magnitude() or e.magnitudes[0]).mag
        if size < 1.5 or ((others > -60) & (others < 45)).any():  # another event disturbs it
            continue
        picks = {}
        for p in e.picks:
            if p.phase_hint in ("P", "S"):
                picks.setdefault(p.waveform_id.station_code, {}).setdefault(p.phase_hint, p.time)
        for station, t in picks.items():
            if len(t) < 2:
                continue
            start = t["P"] - 10
            st = waves.select(station=station).slice(start, t["S"] + 25).copy().detrend("demean")
            if len(st) == 3 and len({tr.stats.npts for tr in st}) == 1:
                rate = st[0].stats.sampling_rate
                rows.append((station, size, *ratios(np.array([tr.data for tr in st], float), rate, 10.0, t["S"] - start, (1.0, 8.0))))
    return pd.DataFrame(rows, columns=["station", "size", *RATIOS])


def made(strength, decay):
    events = case.hour_of_events("quiet", np.random.default_rng([case.SEED, 5]))
    events = events[events.mw >= 1.5]
    times = pd.read_csv(STUDY / "results" / "arrivals.csv").set_index(["place", "depth", "station", "phase"]).travel_time
    rows = []
    for e, rng in zip(events.itertuples(), np.random.default_rng([case.SEED, 6]).spawn(len(events))):
        for i, s in enumerate(case.STATIONS.station):
            motion = records.seismogram(e, i)
            if strength:
                motion = records.scattered(motion, strength, decay, rng)
            motion = np.concatenate([np.zeros((3, 100)), motion, np.zeros((3, 100))], axis=1)
            p, sw = (times[e.place, e.depth, s, w] + 100 / case.RATE for w in "PS")
            rows.append((s, e.mw, *ratios(motion, case.RATE, p, sw)))
    return pd.DataFrame(rows, columns=["station", "size", *RATIOS])


found = real()
measured = np.log10(found[RATIOS]).median()
spread = np.log10(found.groupby("station").after_S.agg(["median", "count"]).query("count >= 3")["median"]).std()
counts = {f"{r}_count": int(found[r].count()) for r in RATIOS}  # records whose noise and S leave the ratio
rows = [dict(records="real", count=len(found), **counts, **found[RATIOS].median())]
for strength in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
    for decay in (6.0, 8.0, 10.0, 12.0, 16.0) if strength else (np.nan,):
        r = made(strength, decay)
        off = np.sqrt(((np.log10(r[RATIOS]).median() - measured) ** 2).mean()) if strength else np.nan
        rows.append(dict(records="made up", strength=strength, decay=decay, count=len(r), **r[RATIOS].median(), off=off))
table = pd.DataFrame(rows)
table.round(4).to_csv(STUDY / "results" / "scatter.csv", index=False)
print(table.round(3).to_string(), f"spread of log10(after_S) between stations: {spread:.2f}", sep="\n")
