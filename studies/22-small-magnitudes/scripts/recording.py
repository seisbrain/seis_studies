# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of one draw, and the catalog that goes with them."""

import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seismograms as sg  # noqa: E402
from seis.core import to_tables, traveltime  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
EVENTS = case.sources()
SAMPLES = round((case.BEFORE + case.AFTER) * case.RATE) + 1
#: The corners with which a user removes the instrument's response (Hz), below and above the band used.
CORNERS = (0.1, 0.2, 22.0, 24.5)


def ground():
    """The true ground velocity: (event, station, component Z N E, time), without noise and sites."""
    traces = np.load(STUDY / "data" / "basis.npz")["traces"]
    azimuth = np.radians(case.STATIONS.azimuth.to_numpy())
    out = np.zeros((len(EVENTS), len(case.STATIONS), 3, SAMPLES))
    for i, e in enumerate(EVENTS.itertuples()):
        tensor = sg.moment_tensor(e.strike, e.dip, e.rake)
        for j, a in enumerate(azimuth):
            b = traces[case.DEPTHS.index(e.depth), j]
            z, r, t = sg.velocity(sg.combine(b, tensor, np.degrees(a)), e.m0, e.fc, case.RATE)
            out[i, j, :, -len(z):] = z, r * np.cos(a) - t * np.sin(a), r * np.sin(a) + t * np.cos(a)
    return out


def draw(number):
    """The sites (a factor and a kappa for each station) and the noise of draw `number`."""
    rng = np.random.default_rng([case.SEED, 2, number])
    n = len(case.STATIONS)
    sites = pd.DataFrame(dict(draw=number, station=case.STATIONS.station, factor=rng.normal(0, case.SITE, n),
                              kappa=rng.uniform(*case.KAPPA, n), louder=rng.normal(0, case.NOISE, n)))
    f = np.fft.rfftfreq(SAMPLES, 1 / case.RATE)
    level = np.zeros(len(f))
    level[1:] = case.noise_level(f[1:]) / (2 * np.pi * f[1:])  # of the velocity
    white = np.fft.rfft(rng.normal(0, np.sqrt(case.RATE / 2), (len(EVENTS), n, 3, SAMPLES)))
    noise = np.fft.irfft(white * level, SAMPLES) * 10 ** (sites.louder.to_numpy() / 20)[:, None, None]
    return sites, noise


def recorded(ground_velocity, sites=None, noise=None):
    """The records after the response is removed: the ground through the sites, plus the noise."""
    f = np.fft.rfftfreq(SAMPLES, 1 / case.RATE)
    a, b, c, d = CORNERS
    shape = 0.5 * (1 - np.cos(np.pi * np.clip((f - a) / (b - a), 0, 1))) * 0.5 * (1 + np.cos(np.pi * np.clip((f - c) / (d - c), 0, 1)))
    through = np.ones((len(case.STATIONS), len(f)))
    if sites is not None:
        through = 10 ** sites.factor.to_numpy()[:, None] * np.exp(-np.pi * sites.kappa.to_numpy()[:, None] * f)
    spectrum = np.fft.rfft(ground_velocity) * through[:, None]
    if noise is not None:
        spectrum = spectrum + np.fft.rfft(noise)
    return np.fft.irfft(spectrum * shape, SAMPLES)


def stream(records, events):
    """The records of `events` (rows of EVENTS) as ObsPy's traces."""
    out = obspy.Stream()
    for i in events.index:
        start = obspy.UTCDateTime(events.time[i].isoformat()) - case.BEFORE
        for j, station in enumerate(case.STATIONS.station):
            for k, component in enumerate("ZNE"):
                out += obspy.Trace(records[i, j, k], dict(network="XX", station=station, channel=f"HH{component}",
                                                          sampling_rate=case.RATE, starttime=start))
    return out


def catalog(events, too_deep=0.0):
    """The events at their true places and times, or `too_deep` (m), with the exact picks."""
    model = case.velocity_model()
    ids = "smi:local/" + events.event
    origins = pd.DataFrame(dict(event_id=ids, time=events.time, latitude=case.MIDDLE[0], longitude=case.MIDDLE[1],
                                depth=events.depth + too_deep))
    picks = []
    for i, e in zip(ids, events.itertuples()):
        for s in case.STATIONS.itertuples():
            for phase in "PS":
                t, _ = traveltime.first_arrival(model, e.depth, s.distance, phase)
                picks.append((i, "XX", s.station, "HHZ" if phase == "P" else "HHN", phase, e.time + pd.to_timedelta(t, unit="s")))
    picks = pd.DataFrame(picks, columns=["event_id", "network", "station", "channel", "phase_hint", "time"])
    return to_tables({"events": pd.DataFrame(dict(event_id=ids)), "origins": origins, "picks": picks})
