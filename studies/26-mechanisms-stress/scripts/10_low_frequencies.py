# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Are the seismograms right in the band of the moment tensors, also for shallow sources? The original
hspec96 has errors at low frequencies that seis's version does not have. All with the default `alp`
and `xfac`:

The first version of the check failed. It had no quiet time around the traces, kept the attenuation and
compared with QSEIS at 2 km too. The limits are those of that version. Not checked: layered models nearer
than 5 km, and the sampling rate and `frequency_max` of ISOLA's stores (user.py).

- `whole space`: seis's hspec96 against the exact formula, near the source;
- `store`: seis's hspec96 in the user's model, at depths of trial sources, one of them at the top of a
  layer (15 km), against another method, QSEIS, as seis has it (`synthetic.qseis`); `true store` the same
  in the true model (2 and 16 km), for 07_stated_errors.py. Both without attenuation, as hspec96's
  slows low frequencies down and QSEIS's does not. From 5 km on;
- `records`: the original hspec96 in the true model, at depths of true events (the shallowest of the
  large events is at 5.0 km), as 01_records.py uses it, against seis's.

`traces` is the largest difference of the eight basic sources together, in % of their largest value at
that distance; `mechanisms` that of five mechanisms seen from twelve sides, each in % of its own.
`start` is the first sample of the traces, before any wave, in % of their largest value: seis's must
begin at zero; the original's have an offset, which 01_records.py takes off. All sources are steps of
moment turned into ground velocity, in the band.

The limits are `ALLOWED`, that of 01_records.py, for `traces` (`mechanisms` in the whole space), and
`ALLOWED_START`. The study stops if one is exceeded. Writes results/low_frequencies.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import seismograms as sg  # noqa: E402
import user  # noqa: E402
from seis import synthetic  # noqa: E402
from seis.test.reference import hspec96 as original  # noqa: E402

ALLOWED, ALLOWED_START = 3.0, 1.0  # %
DISTANCES = np.array([2, 5, 10, 20, 30, 45, 68]) * 1e3
TRUE_DEPTHS = [5018.0, 6000.0, 7000.0, 9000.0, 12979.0]
TRIAL_DEPTHS = {"store": [1e3, 2e3, 3e3, 4e3, 5e3, 6e3, 8e3, 10e3, 15e3, 20e3], "true store": [1e3, 2e3, 3e3, 4e3, 5e3, 8e3, 16e3]}
SPACE = dict(vp=6000.0, vs=3460.0, density=2700.0)
MECHANISMS = [sg.moment_tensor(*m) for m in ((30, 60, 40), (200, 80, -100), (100, 45, 90), (10, 90, 0), (55, 90, 180))]
RATE, BRUNE = case.MADE_AT, 1.0  # samples a second; Hz
TIMES = np.arange(round(-10 * RATE), round(70 * RATE)) / RATE  # s after the origin time: a trace without its highest frequencies rings before
HIGHEST = 0.6  # Hz: four times the highest frequency that is used


def layered(layers, attenuation=True):
    n = len(layers["depth_min"])
    return user.model(layers if attenuation else layers | dict(qp=[np.inf] * n, qs=[np.inf] * n))


def from_store(engine, model, depth, distances=DISTANCES, **settings):
    """(distance, component of sg.NAMES, time) at `TIMES`, and the first samples in %."""
    block = engine.compute(model, source_depths=[depth], distances=distances, sampling_rate=RATE, duration=60.0, frequency_max=HIGHEST, components=sg.NAMES, settings=settings)[0]
    data, t0, last = np.asarray(block.data)[0, 0].astype(float), block.get_array("t0")[0, 0], block.get_array("static")[0, 0]
    lag = np.arange(data.shape[-1]) / RATE
    traces = np.array([[np.interp(TIMES, t + lag, trace, left=0.0, right=end) for trace, end in zip(one, ends)] for t, one, ends in zip(t0, data, last)])
    return traces, 100 * np.abs(data[..., 0]).max(1) / np.abs(data).max((1, 2))


def from_original(depth):
    """The same by the original, without its offset."""
    out = original.compute_arrays(layered(case.LAYERS), source_depths=[depth], distances=DISTANCES, sampling_rate=RATE, duration=case.SHAKING, timeout=3600)
    data = out["data"][0, 0][:, [out["components"].index(n) for n in sg.NAMES]]
    offset = data[..., :6].mean(-1, keepdims=True)
    ends = (TIMES < 0).sum(), (TIMES >= data.shape[-1] / RATE).sum()
    traces = np.concatenate([np.zeros((*data.shape[:2], ends[0])), data - offset, np.repeat((data - offset)[..., -1:], ends[1], axis=-1)], axis=-1)  # at rest
    return traces, 100 * np.abs(offset[..., 0]).max(1) / np.abs(data).max((1, 2))


def apart(a, b):
    band = butter(4, case.BAND, "bandpass", fs=RATE, output="sos")
    rest = [(0, 0)] * (a.ndim - 1) + [(round(60 * RATE),) * 2]  # as in the records, the ground is at rest before and after
    a, b = (sosfiltfilt(band, np.pad(x, rest)) for x in (a, b))
    return 100 * np.abs(a - b).max() / np.abs(b).max()


def moving(traces):
    return sg.velocity(traces, 1.0, BRUNE, RATE)


def seen(traces):
    """The ground velocity of every mechanism from every side."""
    return [moving(sg.combine(traces, m, azimuth)) for m in MECHANISMS for azimuth in range(0, 360, 30)]


def exact(depth, distance):
    """`seen` in the whole space, by the exact formula."""
    def moment(t):
        x = 2 * np.pi * BRUNE * np.maximum(t, 0)
        return 1 - np.exp(-x) * (1 + x)

    out = []
    for m in MECHANISMS:
        for azimuth in range(0, 360, 30):
            s, c = np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))
            north, east, down = sg.whole_space(m, [(distance * c, distance * s, -depth)], **SPACE, times=TIMES, moment=moment)[0]
            out.append(np.gradient(np.array([-down, north * c + east * s, east * c - north * s]), 1 / RATE, axis=-1))
    return out


rows = []


def add(what, depth, distances, start, traces, mechanisms):
    rows.extend(dict(traces_of=what, depth=depth, distance=d, traces=t, mechanisms=m, start=s) for d, s, t, m in zip(distances, start, traces, mechanisms))
    print(pd.DataFrame(rows[-len(distances):]).round(3).to_string(index=False, header=False), flush=True)


def compare(what, depth, ours, start, theirs, distances=DISTANCES):
    add(what, depth, distances, start, [apart(moving(a), moving(b)) for a, b in zip(ours, theirs)],
        [max(apart(x, y) for x, y in zip(seen(a), seen(b))) for a, b in zip(ours, theirs)])


def main():
    space = seis.LayeredModel(depth_min=[0.0], vp=[SPACE["vp"]], vs=[SPACE["vs"]], density=[SPACE["density"]], qp=[np.inf], qs=[np.inf])
    near = DISTANCES[:4]
    for depth in (1e3, 2e3, 5e3):
        ours, start = from_store(synthetic.hspec96, space, depth, near, top_boundary="halfspace")
        add("whole space", depth, near, start, [np.nan] * len(near), [max(apart(x, y) for x, y in zip(seen(a), exact(depth, d))) for a, d in zip(ours, near)])
    for what, layers in (("store", case.TEXTBOOK), ("true store", case.LAYERS)):
        for depth in TRIAL_DEPTHS[what]:
            (ours, start), (theirs, _) = (from_store(e, layered(layers, attenuation=False), depth, DISTANCES[1:]) for e in (synthetic.hspec96, synthetic.qseis))
            compare(what, depth, ours, start, theirs, DISTANCES[1:])
    for depth in TRUE_DEPTHS:
        compare("records", depth, *from_original(depth), from_store(synthetic.hspec96, layered(case.LAYERS), depth)[0])
    table = pd.DataFrame(rows)
    table["allowed"], table["allowed_start"] = ALLOWED, np.where(table.traces_of == "records", np.nan, ALLOWED_START)
    table.to_csv(Path(__file__).resolve().parents[1] / "results" / "low_frequencies.csv", index=False, float_format="%.3g")
    print(table.groupby("traces_of", sort=False)[["traces", "mechanisms", "start"]].max().round(3).to_string())
    if (table.traces.fillna(table.mechanisms) > table.allowed).any() or (table.start > table.allowed_start).any():
        raise SystemExit("the seismograms are not good enough at low frequencies")


if __name__ == "__main__":
    main()
