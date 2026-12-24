# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The first arrival in flat layers, by the exact formulas: the direct ray, and the waves along
the top of each layer below the source. No program that is tested makes these times."""

import numpy as np


def first_arrival(tops, speed, depth, distance):
    """Seconds from a source at `depth` to a station on the surface at `distance` (m)."""
    tops, speed = np.asarray(tops, float), np.asarray(speed, float)
    thick = np.diff(np.append(tops, np.inf))
    above = np.clip(depth - tops, 0, thick)  # m of each layer that the way up crosses
    passed = above > 0

    def way(p):  # distance and time of the ray up with slowness p
        cos = np.sqrt(1 - (p * speed[passed]) ** 2)
        return (above[passed] * p * speed[passed] / cos).sum(), (above[passed] / (speed[passed] * cos)).sum()

    low, high = 0.0, 1 / speed[passed].max()
    for _ in range(100):
        p = (low + high) / 2
        low, high = (p, high) if way(p)[0] < distance else (low, p)
    times = [way(low)[1]]
    for k in np.flatnonzero(tops >= depth):  # down to the top of layer k, along it, and up
        if speed[k] <= speed[:k].max():
            continue
        crossed = above[:k] + 2 * (thick[:k] - above[:k])
        cos = np.sqrt(1 - (speed[:k] / speed[k]) ** 2)
        if distance >= (crossed * speed[:k] / speed[k] / cos).sum():
            times.append(distance / speed[k] + (crossed * cos / speed[:k]).sum())
    return min(times)
