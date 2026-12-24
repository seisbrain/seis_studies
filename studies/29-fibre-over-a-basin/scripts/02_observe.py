# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the user gets: strain rate along the cable and motion at the stations, with noise.

Reads data/motion/. Writes data/observed/<ground>-<draw>.npz (all that the user has) and
data/places-<draw>.npz (where the channels really are). Draw "clean" has no noise, no slack and no
loose stretch: the baseline alone uses it. The draws are the same for all grounds.

A channel is the difference of the motion along the fibre at the two ends of its gauge, over the
gauge length. The fibre follows the slope of the ground.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
C = case.CABLE
SOURCES = [*case.BLOWS, *case.EVENTS]
BEGIN = -1.0  # of the records (s)


def pulse(records, lead, event):
    """From the program's Ricker pulse to one with a flat spectrum: a short push for a blow, a slip
    that stays for an event. `records` begin `lead` before the source's time 0, the result at BEGIN."""
    n = records.shape[-1]
    long = 4096
    f = np.fft.rfftfreq(long, 1 / case.RATE)
    low = f**2 + case.LOWEST**2
    change = np.sqrt(np.pi) / 2 * case.CORNER**3 / low
    if event:  # weaker still below LOWEST: a slip that stays moves the edges of the section for ever
        change = change * f / (2j * np.pi * low)
    begin = lead + BEGIN  # from the first sample
    spectrum = np.fft.rfft(records, long) * change * np.exp(2j * np.pi * f * begin)
    return np.fft.irfft(spectrum, long)[..., :n + round(-begin * case.RATE)]


def motion(name, source, variant=""):
    """Places (m), and the velocity along x and up with the pulse of case.py: (place, sample)."""
    with np.load(DATA / "motion" / ("-".join(filter(None, (name, source.replace(" ", "_"), variant))) + ".npz")) as f:
        along, up = (pulse(f[k].astype(float), float(f["lead"]), source in case.EVENTS) for k in ("along", "up"))
        return f["x"], along, up


def places(rng):
    """The channels' true x, that of both ends of their gauges, and x as the user takes it.

    `rng` None: a fibre without slack. The way over the hill is 0.3 % longer than x at most, so that
    what the slack does along x is what it does along the ground.
    """
    n = round(C["length"] / C["patch"])
    slack = np.zeros(n) if rng is None else rng.gamma(0.2, size=n)  # a few stretches have most of it
    per = np.ones(n) if rng is None else 1 + C["longer"] * slack / slack.mean()
    fibre = np.r_[0, np.cumsum(per * C["patch"])]  # its length where each stretch begins
    x = np.arange(n + 1) * C["patch"]
    half = C["gauge"] / 2
    middle = np.arange(half, fibre[-1] - half + 1e-6, C["spacing"])
    true = np.interp(middle, fibre, x)
    ends = np.interp(middle - half, fibre, x), np.interp(middle + half, fibre, x)
    taken = np.interp(middle, np.interp(C["known"], x, fibre), C["known"])
    return true, ends, taken


def strain_rate(name, x, along, up, ends):
    """At channels whose gauges have these two ends."""
    z = -ground.height(name, np.array(ends))
    dx, dz = np.diff(ends, axis=0)[0], np.diff(z, axis=0)[0]
    way = np.hypot(dx, dz)
    at = CubicSpline(x, np.eye(len(x)))
    difference = at(ends[1]) - at(ends[0])
    return (difference @ along * (dx / way)[:, None] + difference @ up * (dz / way)[:, None]) / C["gauge"]


def draw_noise(rng, records, true):
    """Records of the cable (channel, sample) with all that spoils them."""
    size = np.median(np.abs(records).max(1))
    loose = (true > C["loose"][0]) & (true < C["loose"][1])
    records = records * np.where(loose, C["weaker"], 1.0)[:, None]
    own = rng.normal(size=records.shape) * np.where(loose, C["noisier"], 1.0)[:, None]
    return records + size * (C["noise"] * own + C["common"] * rng.normal(size=records.shape[1]))


def observe(name):
    ready = {s: motion(name, s) for s in (*SOURCES, *(case.INSIDE if case.GROUNDS[name]["soft"] == "basin" else ()))}
    at = [int(np.argmin(np.abs(ready[SOURCES[0]][0] - x))) for x in case.STATIONS.x]
    for draw in ("clean", *range(case.DRAWS)):
        rng = None if draw == "clean" else np.random.default_rng([case.SEED, draw])
        true, ends, taken = places(rng)
        cable, stations = [], []
        for x, along, up in ready.values():
            records = strain_rate(name, x, along, up, ends)
            two = np.stack([along[at], up[at]], axis=1)  # (station, component, sample)
            if rng is not None:
                records = draw_noise(rng, records, true)
                two = two + case.STATION_NOISE * np.abs(two).max(-1, keepdims=True) * rng.normal(size=two.shape)
            cable.append(records)
            stations.append(two)
        np.savez(DATA / "observed" / f"{name}-{draw}.npz", sources=list(ready), x=taken, cable=np.array(cable, np.float32),
                 stations=np.array(stations, np.float32), begin=BEGIN, rate=case.RATE)
        np.savez(DATA / f"places-{draw}.npz", x=true, taken=taken)
    return name


def main():
    (DATA / "observed").mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(3, case.WORKERS)) as pool:
        for name in pool.map(observe, sys.argv[1:] or case.GROUNDS):
            print(name, flush=True)


if __name__ == "__main__":
    main()
