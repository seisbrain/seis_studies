# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of the 20 largest events by the original hspec96, and three checks before them.

1. First motions: the sign of the first P wave in hspec96's seismograms, against the rays of
   rays.py and truth.py, from which the polarities are drawn. All 20 events of the first draw.
2. In a whole space, the displacement made from hspec96's traces against the exact one.
3. The nearest and the farthest record against those from a run twice as long, as too short a run wraps around.
   2 and 3 in the band of the moment tensors, in % of the largest value.

Writes data/records-<draw>.npz (ground velocity, m/s: event, station, component Z N E, time),
results/check.json and results/first_motions.csv. Stops if a check fails.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, resample, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import rays  # noqa: E402
import seismograms as sg  # noqa: E402
import truth  # noqa: E402
from seis.core import velocity  # noqa: E402
from seis.test.reference import hspec96  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
JOBS = int(os.environ.get("JOBS", 6))  # runs of hspec96 at once
ALLOWED = 3.0  # %
CLEAR = 0.1  # |P| above which the first motion must agree
GROUND = velocity.layered_model(**case.LAYERS)
STATIONS = case.STATIONS.iloc[: case.NETWORKS[0]]


def basis(model, depth, distances, rate, duration, **options):
    """(distance, component of sg.NAMES, time), from the origin time on. The traces have a small
    constant offset, which is taken off: the mean of the first six samples, before any wave comes."""
    order = np.argsort(distances)
    out = hspec96.compute_arrays(model, source_depths=[depth], distances=np.asarray(distances, float)[order],
                                 sampling_rate=rate, duration=duration, timeout=3600, **options)
    traces = out["data"][0, 0][:, [out["components"].index(n) for n in sg.NAMES]]
    return (traces - traces[..., :6].mean(-1, keepdims=True))[np.argsort(order)]


def paths(event):
    """Distance and azimuth (degrees) of the stations from an event."""
    east, north = STATIONS.x.to_numpy() - event.x, STATIONS.y.to_numpy() - event.y
    return np.hypot(east, north), np.degrees(np.arctan2(east, north)) % 360


def corner(event, m0):
    vs = case.LAYERS["vs"][np.searchsorted(case.LAYERS["depth"], event.depth, side="left") - 1]
    return 0.3724 * vs * (16 * case.STRESS_DROP / (7 * m0)) ** (1 / 3)  # Brune's radius, Eshelby's stress drop


# --- Check 1: first motions -----------------------------------------------------------------------
def first_motions(event, rate=40.0, length=0.15):
    """The vertical displacement's largest value in the first 0.15 s after the first arrival."""
    distance, azimuth = paths(event)
    traces, tensor = basis(GROUND, event.depth, distance, rate, 16.0), sg.moment_tensor(event.strike, event.dip, event.rake)
    rows = []
    for station, d, a, b in zip(STATIONS.station, distance, azimuth, traces):
        takeoff, time, wave = rays.first(case.LAYERS["depth"], case.LAYERS["vp"], event.depth, d)
        up = cumulative_trapezoid(sg.velocity(sg.combine(b, tensor, a), 1.0, 5.0, rate), dx=1 / rate, initial=0)[0]
        i = round(time * rate)
        first = up[i : i + round(length * rate) + 1]
        rows.append((event.event, station, d, takeoff, wave, truth.radiation(tensor, a, takeoff)[0], first[np.abs(first).argmax()]))
    return rows


def apart(a, b, rate=case.MADE_AT):
    """The largest difference of two sets of three components, in % of the largest value of `b`."""
    band = butter(4, case.BAND, "bandpass", fs=rate, output="sos")
    a, b = sosfiltfilt(band, a), sosfiltfilt(band, b)
    return 100 * float(np.abs(a - b).max() / np.abs(b).max())


# --- Check 2: a whole space -----------------------------------------------------------------------
def whole_space_check(depth=9_000.0, distances=(2e3, 8e3, 20e3, 68e3), fc=1.0, azimuth=37.0):
    space = dict(vp=6000.0, vs=3500.0, density=2700.0)
    layer = velocity.layered_model([0.0], [space["vp"]], [space["vs"]], density=[space["density"]], qp=[np.inf], qs=[np.inf])
    found = basis(layer, depth, distances, case.MADE_AT, case.SHAKING, top_boundary="halfspace")
    times = np.arange(found.shape[-1]) / case.MADE_AT

    def moment(t):
        x = 2 * np.pi * fc * np.maximum(t, 0)
        return 1 - np.exp(-x) * (1 + x)

    s, c, worst = np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth)), 0.0
    for mechanism in ((30, 60, 40), (200, 80, -100), (100, 45, 90)):
        tensor = sg.moment_tensor(*mechanism)
        for d, b in zip(distances, found):
            ours = cumulative_trapezoid(sg.velocity(sg.combine(b, tensor, azimuth), 1.0, fc, case.MADE_AT), dx=1 / case.MADE_AT, initial=0)
            north, east, down = sg.whole_space(tensor, [(d * c, d * s, -depth)], **space, times=times, moment=moment)[0]
            worst = max(worst, apart(ours, np.array([-down, north * c + east * s, east * c - north * s])))
    return worst


def long_check():
    """At the two ends of the distances there are, for the shallowest and the deepest events."""
    worst = 0.0
    for depth in case.DEPTHS:
        short, long = (basis(GROUND, depth, [2e3, 68e3], case.MADE_AT, k * case.SHAKING) for k in (1, 2))
        worst = max(worst, *(apart(a, b[:, : a.shape[-1]]) for a, b in zip(short, long)))
    return worst


# --- The records ----------------------------------------------------------------------------------
def ground(event):
    """The ground velocity of one event at the 12 stations: (station, component Z N E, time)."""
    distance, azimuth = paths(event)
    traces = basis(GROUND, event.depth, distance, case.MADE_AT, case.SHAKING)
    tensor, m0 = sg.moment_tensor(event.strike, event.dip, event.rake), 10 ** (1.5 * event.mw + 9.1)
    before, total = round(case.BEFORE * case.MADE_AT), round((case.BEFORE + case.AFTER) * case.MADE_AT)
    out = np.zeros((len(STATIONS), 3, total))
    for j, (a, b) in enumerate(zip(azimuth, traces)):
        b = np.concatenate([b, np.repeat(b[:, -1:], total - before - b.shape[-1], axis=1)], axis=1)  # at rest
        z, r, t = sg.velocity(sg.combine(b, tensor, a), m0, corner(event, m0), case.MADE_AT)
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        out[j, :, before:] = z, r * c - t * s, r * s + t * c
    return resample(out, round((case.BEFORE + case.AFTER) * case.RATE), axis=-1)


def noise(draw, shape):
    rng = np.random.default_rng([case.SEED, draw, 5])
    f = np.fft.rfftfreq(shape[-1], 1 / case.RATE)
    level = np.zeros(len(f))
    level[1:] = case.noise_level(f[1:]) / (2 * np.pi * f[1:])  # of the velocity
    white = np.fft.rfft(rng.normal(0, np.sqrt(case.RATE / 2), shape))
    louder = 10 ** (rng.normal(0, case.NOISE, shape[1]) / 20)
    return np.fft.irfft(white * level, shape[-1]) * louder[:, None, None]


def largest(draw):
    return truth.events(draw).dropna(subset="mw")


with ThreadPoolExecutor(JOBS) as pool:
    motions = pool.map(first_motions, largest(1).itertuples())
    space, long = pool.submit(whole_space_check), pool.submit(long_check)
    motions = pd.DataFrame([r for rows in motions for r in rows],
                           columns=["event", "station", "distance", "takeoff", "wave", "p", "hspec96"])
    clear = motions[motions.p.abs() > CLEAR]
    check = dict(first_motions=len(motions), first_motions_same=int((np.sign(motions.p) == np.sign(motions.hspec96)).sum()),
                 clear=len(clear), clear_same=int((np.sign(clear.p) == np.sign(clear.hspec96)).sum()),
                 allowed_percent=ALLOWED, whole_space_percent=round(space.result(), 2), twice_as_long_percent=round(long.result(), 2))
    print(check, flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "check.json").write_text(json.dumps(check, indent=1) + "\n")
    motions.round(dict(distance=0, takeoff=2, p=4)).to_csv(RESULTS / "first_motions.csv", index=False, float_format="%.6g")
    if check["clear_same"] < check["clear"] or max(check["whole_space_percent"], check["twice_as_long_percent"]) > ALLOWED:
        raise SystemExit("the seismograms or the rays are not good enough")

    for draw in range(1, case.TENSOR_DRAWS + 1):
        velocities = np.array(list(pool.map(ground, largest(draw).itertuples())))
        records = velocities + noise(draw, velocities.shape)
        records[:, STATIONS.station.eq(truth.reversed_station(draw)).to_numpy().argmax(), 0] *= -1
        np.savez(STUDY / "data" / f"records-{draw}.npz", records=records.astype(np.float32))
        print("records of draw", draw, flush=True)
