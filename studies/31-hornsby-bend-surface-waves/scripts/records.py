# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of a shot, from its Seismic Unix file (seis reads none)."""

from pathlib import Path

import numpy as np

import case
import seis

DATA = Path(__file__).resolve().parents[1] / "data" / "hornsby-bend"


def path(array, source, offset):
    return DATA / f"{source}_{case.ARRAYS[array][0]}_-{offset}m_0.su"


def read(file):
    """Places along the line (m), samples (channel, time) and the sampling interval (s)."""
    raw = np.fromfile(file, "u1")
    n, step = raw[114:118].view(">u2").astype(int)       # samples of a trace, and µs between them
    traces = raw.reshape(-1, 240 + 4 * n)                 # a header of 240 bytes, then the samples
    places = traces[:, 80:84].copy().view(">i4")[:, 0] / 1000
    return places, traces[:, 240:].copy().view(">f4").astype(float), step * 1e-6


def shot(array, source, offset):
    """A patch with the channels of the first 94 m, each without its mean."""
    x, data, step = read(path(array, source, offset))
    on = x <= case.LINE + 0.1
    data = data[on] - data[on].mean(axis=1, keepdims=True)
    return seis.Patch.from_timeseries(data, start="2020-12-18", step=step, distance=x[on])
