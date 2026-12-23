# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of the made-up sensors, from the seismograms that 01_truth.py computed.

    shots(site, draw)               one array for each blow: a row for each geophone
    noise(site, kind, draw, hour)   an hour: a row for each sensor of the line, then of the pair
    seismogram(site, distance)      one blow, recorded far away without any noise

The shots with draw=None and the noise with clean=True have no noise of the sensors, no bad
sensors and no glitches.
"""

import zlib
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.sparse import csr_array

import case

DATA = Path(__file__).resolve().parents[1] / "data"


def _rng(*what):
    return np.random.default_rng([case.SEED, *(zlib.crc32(str(w).encode()) for w in what)])


def _bad(rng, n, d):
    """Which sensors are dead and which too loud (never the first, which the others need)."""
    chosen = rng.choice(np.arange(1, n), d["dead"] + d["loud"], replace=False)
    return chosen[:d["dead"]], chosen[d["dead"]:]


def shot_distances():
    d = case.SHOTS
    return d["before"][:, None] + d["geophones"]


def shots(site, draw=None):
    d = case.SHOTS
    with np.load(DATA / f"shots-{site}.npz") as f:
        x = f["velocity"][np.searchsorted(f["distance"], shot_distances())]
    f = np.fft.rfftfreq(d["samples"], 1 / d["rate"])
    x = np.fft.irfft(np.fft.rfft(x) * np.exp(-((f / d["highest"]) ** 2)), d["samples"])
    if draw is None:
        return x
    rng = _rng("shots", draw)
    own = np.full(x.shape[1], d["noise"] * np.median(np.abs(x[0]).max(axis=1)))
    dead, loud = _bad(rng, len(own), d)
    own[loud] *= d["louder"]
    x = x + own[:, None] * rng.normal(size=x.shape)
    x[:, dead] = 0.0
    return x


def between(distances, grid, reach=8):
    """The weights (Lanczos) that give the seismograms at `distances` from those on the even `grid`."""
    at = (np.asarray(distances) - grid[0]) / (grid[1] - grid[0])
    column = np.floor(at).astype(int)[:, None] + np.arange(1 - reach, reach + 1)
    off = at[:, None] - column
    weight = np.sinc(off) * np.sinc(off / reach)
    row = np.repeat(np.arange(len(at)), 2 * reach)
    inside = (column >= 0) & (column < len(grid))
    if not inside[:, reach - 1:reach + 1].all():
        raise ValueError(f"distances: {distances.min():.0f} to {distances.max():.0f} m, computed up to {grid[-1]:.0f} m")
    keep = inside.ravel()
    return csr_array((weight.ravel()[keep].astype("float32"), (row[keep], column.ravel()[keep])), shape=(len(at), len(grid)))


def sensors():
    return np.r_[case.NOISE["line"], case.NOISE["pair"]]


def _spread(rng, n, low, high, inner, outer):
    """x and y of `n` places spread evenly over a part of a ring around the middle of the line."""
    r = np.sqrt(rng.uniform((inner / outer) ** 2, 1, n)) * outer
    a = np.radians(rng.uniform(low, high, n))
    return np.c_[case.NOISE["line"].mean() + r * np.cos(a), r * np.sin(a)]


def sources(kind, rng):
    """x and y of an hour's sources, the last of which pass by."""
    d, places = case.NOISE, sensors()
    far = np.empty((0, 2))
    while len(far) < d["sources"]:
        new = _spread(rng, 2 * d["sources"], *d["kinds"][kind])
        away = np.hypot(new[:, :1] - places, new[:, 1:]).min(axis=1)
        far = np.concatenate([far, new[away >= d["nearest"]]])
    beside = rng.uniform(40, 300, d["passing"]) * rng.choice([-1, 1], d["passing"])
    along = rng.uniform(d["line"][0], d["line"][-1], d["passing"])
    return np.concatenate([far[:d["sources"]], np.c_[along, beside]])


def seismogram(site, distance):
    """The clean record of one blow, at one of the distances of the grid."""
    with np.load(DATA / f"noise-{site}.npz") as f:
        x = f["velocity"][np.flatnonzero(f["distance"] == distance)[0]]
    return fft.irfft(fft.rfft(x) * band(len(x), case.NOISE["rate"]), len(x))


def band(samples, rate):
    f = np.fft.rfftfreq(samples, 1 / rate)
    return np.interp(f, case.NOISE["band"], [0, 1, 1, 0])


def noise(site, kind, draw, hour, clean=False):
    d = case.NOISE
    rng = _rng("noise", kind, draw, hour)
    with np.load(DATA / f"noise-{site}.npz") as f:
        grid, waves = f["distance"], f["velocity"]
    # each source rumbles for a while: random, louder in the middle
    long, rumble = 2 * d["samples"], round(d["rumble"] * d["rate"])
    loudness = np.sin(np.pi * (np.arange(rumble) + 0.5) / rumble)
    waves = (fft.rfft(waves, long) * band(long, d["rate"])).astype("complex64")
    places, total = sensors(), round(3600 * d["rate"])
    where = sources(kind, rng)
    first = rng.integers(-long, total, len(where))
    size = np.exp(d["spread"] * rng.normal(size=len(where)))
    out = np.zeros((len(places), total + 2 * long), "float32")
    for i in range(0, len(where), 250):
        far = np.hypot(where[i:i + 250, :1] - places, where[i:i + 250, 1:])
        sent = size[i:i + 250, None] * loudness * rng.normal(size=(len(far), rumble))
        some = (between(far.ravel(), grid) @ waves).reshape(*far.shape, -1)
        some = fft.irfft(some * fft.rfft(sent.astype("float32"), long)[:, None], long)
        for one, k in zip(some, first[i:i + 250] + long):
            out[:, k:k + long] += one
    out = out[:, long:-long]
    if clean:
        return out
    n = len(d["line"])
    usual = np.median(out.std(axis=1))
    own = np.full(len(places), d["own"] * usual)
    dead, loud = _bad(_rng("bad", draw), n, d)
    own[loud] *= d["louder"]
    out += own[:, None] * rng.normal(size=out.shape).astype("float32")
    for _ in range(d["glitches"]):
        k = rng.integers(0, total - 100)
        out[rng.integers(0, len(places)), k:k + 40] += 200 * usual
    out[dead] = 0.0
    return out.astype("float32")
