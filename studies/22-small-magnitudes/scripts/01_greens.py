# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The basic traces by the original hspec96, for each depth and station, after two checks.

Check 1: in a whole space, the displacement of an earthquake (corner 1 Hz) made from hspec96's
traces by seismograms.py, against the exact one. Check 2: the traces of the farthest station from
a run twice as long, as too short a run wraps around. Both from 0.5 to 4 Hz, in % of the largest
value. Writes data/basis.npz and results/check.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seismograms as sg  # noqa: E402
import seis  # noqa: E402
from seis.test.reference import hspec96  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
ALLOWED = 3.0  # %


def basis(model, depths, distances, rate, duration, **options):
    """(depth, distance, component of sg.NAMES, time), from the origin time on."""
    out = hspec96.compute_arrays(model, source_depths=depths, distances=distances, sampling_rate=rate,
                                 duration=duration, timeout=3600, **options)
    return out["data"][:, 0][:, :, [out["components"].index(n) for n in sg.NAMES]]


def apart(a, b, rate):
    """The largest difference of two sets of three components, in % of the largest value of `b`."""
    band = butter(4, (0.5, 4.0), "bandpass", fs=rate, output="sos")
    a, b = sosfiltfilt(band, a), sosfiltfilt(band, b)
    return 100 * float(np.abs(a - b).max() / np.abs(b).max())


# Check 1
RATE, CORNER, DEPTH = 40.0, 1.0, 9_000.0
distances = np.array([8e3, 20e3])
space = dict(vp=6000.0, vs=3500.0, density=2700.0)
layer = seis.LayeredModel(depth_min=[0.0], vp=[space["vp"]], vs=[space["vs"]], density=[space["density"]],
                          qp=[np.inf], qs=[np.inf])
found = basis(layer, [DEPTH], distances, RATE, 12.7, top_boundary="halfspace")[0]
times = np.arange(found.shape[-1]) / RATE


def moment(t):
    x = 2 * np.pi * CORNER * np.maximum(t, 0)
    return 1 - np.exp(-x) * (1 + x)


exact_check = []
for mechanism in ((30, 60, 40), (200, 80, -100), (100, 45, 90)):
    tensor, azimuth = sg.moment_tensor(*mechanism), 37.0
    s, c = np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))
    for d, b in zip(distances, found):
        ours = cumulative_trapezoid(sg.velocity(sg.combine(b, tensor, azimuth), 1.0, CORNER, RATE), dx=1 / RATE, initial=0)
        north, east, down = sg.whole_space(tensor, [(d * c, d * s, -DEPTH)], **space, times=times, moment=moment)[0]
        exact_check.append(apart(ours, np.array([-down, north * c + east * s, east * c - north * s]), RATE))

# The traces, and check 2
model = seis.LayeredModel(**case.LAYERS)
traces = basis(model, case.DEPTHS, case.STATIONS.distance, case.RATE, case.AFTER)
last = case.STATIONS.distance.max()
longer = basis(model, [case.DEPTHS[0]], [last], case.RATE, 2 * case.AFTER)[0, 0]
long_check = apart(traces[0, -1], longer[:, : traces.shape[-1]], case.RATE)

check = dict(allowed_percent=ALLOWED, whole_space_percent=round(max(exact_check), 2), twice_as_long_percent=round(long_check, 2))
print(check)
if max(*exact_check, long_check) > ALLOWED:
    raise SystemExit("the seismograms are not good enough")
np.savez(STUDY / "data" / "basis.npz", traces=traces)
(STUDY / "results" / "check.json").write_text(json.dumps(check, indent=1) + "\n")
