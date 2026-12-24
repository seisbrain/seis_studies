# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The continuous records of one hour, and what is true in them."""

import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, fftconvolve, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seismograms as sg  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
STATIONS = list(case.STATIONS.station)
SAMPLES = round(case.HOUR * case.RATE)
NUMBER = {"quiet": 0, "busy": 1}
AUDIBLE = butter(4, (2.0, 15.0), "bandpass", fs=case.RATE, output="sos")  # where small earthquakes are seen


def seismogram(e, station):
    """The ground velocity (Z N E, time from the origin time on) of event `e` at a station."""
    b = _traces()[int(e.place), case.DEPTHS.index(e.depth), station]
    azimuth = np.arctan2(case.STATIONS.x[station] - e.x, case.STATIONS.y[station] - e.y)
    z, r, t = sg.velocity(sg.combine(b, sg.moment_tensor(e.strike, e.dip, e.rake), np.degrees(azimuth)), e.m0, e.fc, case.RATE)
    return np.array([z, r * np.cos(azimuth) - t * np.sin(azimuth), r * np.sin(azimuth) + t * np.cos(azimuth)])


def _traces(store={}):
    if not store:
        store["traces"] = np.load(STUDY / "data" / "basis.npz")["traces"]
    return store["traces"]


def scattered(motion, strength, decay, rng):
    """`motion` followed by its scattered waves, on each component others."""
    n = round(case.SCATTER_LENGTH * case.RATE)
    t = np.arange(1, n + 1) / case.RATE
    tail = rng.normal(size=(3, n)) * np.exp(-t / decay)
    tail *= np.sqrt(strength / (tail**2).sum(1, keepdims=True))
    out = np.concatenate([motion, np.zeros((3, n))], axis=1)
    out[:, 1:] += fftconvolve(motion, tail, axes=1)[:, : out.shape[1] - 1]
    return out


def delayed(motion, p, s, delay_p, delay_s):
    """`motion` with its P wave later by delay_p and its S wave by delay_s, and evenly in between."""
    t = np.arange(motion.shape[1]) / case.RATE
    return CubicSpline(t, motion, axis=1)(np.clip(t - np.interp(t, [p + delay_p, s + delay_s], [delay_p, delay_s]), 0, t[-1]))


def at_site(motion, site):
    """`motion` as the ground below the station makes it: times its factor, and attenuated."""
    f = np.fft.rfftfreq(motion.shape[1], 1 / case.RATE)
    return np.fft.irfft(np.fft.rfft(motion) * 10**site.factor * np.exp(-np.pi * site.kappa * f), motion.shape[1])


def truth(kind, draw):
    """The events, the stations and the arrivals of an hour, with what the user does not know."""
    rng = np.random.default_rng([case.SEED, NUMBER[kind], draw])
    events = case.hour_of_events(kind, rng)
    n = len(STATIONS)
    delay = rng.normal(0, case.DELAY["P"], n)
    sites = pd.DataFrame(dict(
        station=STATIONS, delay_P=delay, delay_S=delay * case.DELAY["S"] / case.DELAY["P"], factor=rng.normal(0, case.SITE, n),
        kappa=rng.uniform(*case.KAPPA, n), louder=rng.normal(0, case.NOISE, n), scatter=10 ** rng.normal(0, case.SCATTER_SPREAD, n)))
    times = pd.read_csv(STUDY / "results" / "arrivals.csv")
    a = events[["event", "seconds", "mw", "place", "depth"]].merge(times, on=["place", "depth"])
    a = a.merge(sites.melt("station", ["delay_P", "delay_S"], "phase", "delay").replace({"delay_P": "P", "delay_S": "S"}), on=["station", "phase"])
    a["seconds"] += a.travel_time + a.delay
    return events, sites, a[["event", "mw", "station", "phase", "distance", "travel_time", "seconds"]]


def noise(sites, rng, bursts=True):
    """An hour of noise (station, Z N E, time), and the bursts in it."""
    f = np.fft.rfftfreq(SAMPLES, 1 / case.RATE)
    level = np.zeros(len(f))
    level[1:] = case.noise_level(f[1:]) / (2 * np.pi * f[1:])  # of the velocity
    out = np.fft.irfft(np.fft.rfft(rng.normal(0, np.sqrt(case.RATE / 2), (len(sites), 3, SAMPLES))) * level, SAMPLES)
    out *= 10 ** (sites.louder.to_numpy() / 20)[:, None, None]
    band = butter(3, case.BURSTS["band"], "bandpass", fs=case.RATE, output="sos")
    for i in range(len(sites) if bursts else 0):
        usual = sosfiltfilt(AUDIBLE, out[i, 0]).std()
        for at in rng.uniform(0, case.HOUR - 10, rng.poisson(case.BURSTS["number"])):
            n = round(rng.uniform(*case.BURSTS["length"]) * case.RATE)
            loud = 10 ** rng.uniform(*np.log10(case.BURSTS["loud"]))
            burst = sosfiltfilt(band, rng.normal(size=(3, n + 200)))[:, 100 : 100 + n] * np.sin(np.pi * np.arange(n) / n) ** 0.5
            start = round(at * case.RATE)
            out[i, :, start : start + n] += loud * usual * burst / burst.std()
    return out


def hour(kind, draw, scatter=1.0, clean=False):
    """The records (station, Z N E, time) of an hour, with its events and arrivals. `scatter`: times the
    usual energy of the scattered waves. `clean`: without noise and bursts.

    The arrivals get `snr`: the largest motion in the second after the arrival (P: until S), on any
    component, over the station's usual noise (standard deviation, without bursts), both from 2 to 15 Hz."""
    events, sites, arrivals = truth(kind, draw)
    seeds = np.random.default_rng([case.SEED, 10 + NUMBER[kind], draw]).spawn(len(events) + 1)
    out = np.zeros((len(STATIONS), 3, SAMPLES))
    travel = arrivals.pivot(index=["event", "station"], columns="phase", values="travel_time")
    largest = {}
    for e, rng in zip(events.itertuples(), seeds):
        for i, s in enumerate(sites.itertuples()):
            p, sw = travel.loc[(e.event, s.station)][["P", "S"]]
            motion = scattered(seismogram(e, i), case.SCATTER * s.scatter * scatter, case.SCATTER_DECAY, rng)
            motion = at_site(delayed(motion, p, sw, s.delay_P, s.delay_S), s)
            first = e.seconds * case.RATE
            start, part = int(np.ceil(first)), np.ceil(first) - first
            t = np.arange(motion.shape[1] - 1)
            motion = CubicSpline(np.arange(motion.shape[1]), motion, axis=1)(t + part)[:, : max(0, SAMPLES - start)]
            out[i, :, start : start + motion.shape[1]] += motion
            seen = np.abs(sosfiltfilt(AUDIBLE, motion)) if motion.shape[1] > 100 else np.zeros((3, 1))
            p, sw = p + s.delay_P, sw + s.delay_S
            for phase, at, end in (("P", p, min(p + 1, sw)), ("S", sw, sw + 1)):
                largest[e.event, s.station, phase] = seen[:, round(at * case.RATE) : round(end * case.RATE)].max(initial=0)
    f = np.fft.rfftfreq(SAMPLES, 1 / case.RATE)
    spectrum = np.fft.rfft(out)
    ground = noise(sites, seeds[-1], bursts=False if clean else True)
    usual = dict(zip(STATIONS, np.median(np.abs(sosfiltfilt(AUDIBLE, ground[:, 0])), axis=-1) / 0.6745))
    if not clean:
        spectrum += np.fft.rfft(ground)
    a, b, c, d = case.CORNERS
    spectrum *= 0.25 * (1 - np.cos(np.pi * np.clip((f - a) / (b - a), 0, 1))) * (1 + np.cos(np.pi * np.clip((f - c) / (d - c), 0, 1)))
    arrivals["snr"] = [largest[r.event, r.station, r.phase] / usual[r.station] for r in arrivals.itertuples()]
    return np.fft.irfft(spectrum, SAMPLES), events, arrivals


def stream(records):
    """The records as ObsPy's traces."""
    start = obspy.UTCDateTime(str(case.START))
    return obspy.Stream([obspy.Trace(records[i, k], dict(network="XX", station=s, channel=f"HH{c}", sampling_rate=case.RATE, starttime=start))
                         for i, s in enumerate(STATIONS) for k, c in enumerate("ZNE")])
