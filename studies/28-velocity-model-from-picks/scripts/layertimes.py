# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""First arrivals in flat layers, from the formulas of the direct wave and of the head waves.

Written for this study from textbook geometry: nothing of it is seis's or another program's. The
source is below the receiver. The first layer reaches up without end.
"""

import numpy as np
from scipy.optimize import brentq


def _crossed(tops, above, below):
    """How much of each layer lies between two depths."""
    top, base = np.r_[-np.inf, tops[1:]], np.r_[tops[1:], np.inf]
    return np.clip(np.minimum(base, below) - np.maximum(top, above), 0, None)


def first_arrival(tops, v, receiver, source, distance):
    """The time (s) from depth `source` to depth `receiver` above it, `distance` away (all m)."""
    h = _crossed(tops, receiver, source)
    used = h > 0
    fastest = v[used].max()

    # Direct: the ray parameter whose ray comes out at `distance`. With p = sin(a) / fastest the
    # search is over tan(a), which has no upper end that a float could miss.
    def ray(tangent):
        p = tangent / np.hypot(1, tangent) / fastest
        cos = np.sqrt(1 - (p * v[used]) ** 2)
        cos = np.where(v[used] == fastest, 1 / np.hypot(1, tangent), cos)
        return p, cos

    def reach(tangent):
        p, cos = ray(tangent)
        return (h[used] * p * v[used] / cos).sum() - distance

    high = distance / h[used & (v == fastest)].sum() + 1
    tangent = brentq(reach, 0, high, xtol=1e-13, rtol=1e-14) if distance > 0 else 0.0
    _, cos = ray(tangent)
    first = (h[used] / v[used] / cos).sum()

    # Head waves: along the top of each faster layer below the source
    for k in range(1, len(tops)):
        if tops[k] < source:
            continue
        legs = _crossed(tops, receiver, tops[k]) + _crossed(tops, source, tops[k])
        slower = legs > 0
        if v[slower].max() >= v[k]:
            continue
        sin = v[slower] / v[k]
        cos = np.sqrt(1 - sin**2)
        if (legs[slower] * sin / cos).sum() <= distance:
            first = min(first, distance / v[k] + (legs[slower] * cos / v[slower]).sum())
    return first


def times(tops, v, stations, events):
    """Times (s), (stations, events), between points (x, y, z) in m."""
    tops, v = np.asarray(tops, float), np.asarray(v, float)
    return np.array([[first_arrival(tops, v, s[2], e[2], np.hypot(*(s - e)[:2])) for e in events] for s in stations])
