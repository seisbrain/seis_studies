# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""First arrivals in flat layers, by the exact formulas: which wave comes first, and the angle at
which it leaves the source, from the downward vertical. Stations are on the surface."""

import numpy as np


def _parts(tops, speed, depth):
    """The layers above the source, the lowest cut at its depth: thickness and speed."""
    tops = np.asarray(tops, float)
    above = np.flatnonzero(tops < depth)
    bottom = np.append(tops[above[1:]], depth)
    return bottom - tops[above], np.asarray(speed, float)[above]


def direct(tops, speed, depth, distance):
    """Ray parameter and time of the wave that goes straight up, by halving."""
    h, v = _parts(tops, speed, depth)
    low, high = 0.0, (1 - 1e-15) / v.max()
    for _ in range(200):
        p = (low + high) / 2
        if (h * p * v / np.sqrt(1 - (p * v) ** 2)).sum() < distance:
            low = p
        else:
            high = p
    p = (low + high) / 2
    c = np.sqrt(1 - (p * v) ** 2)
    return p, (h / (v * c)).sum() if distance == 0 else p * distance + (h * c / v).sum()


def first(tops, speed, depth, distance):
    """(takeoff angle, time, name) of the first arrival: "direct", or the head wave along the top
    of a deeper layer, such as "along 16 km"."""
    tops, speed = np.asarray(tops, float), np.asarray(speed, float)
    at = np.searchsorted(tops, depth, side="left") - 1  # the source's layer
    p, time = direct(tops, speed, depth, distance)
    best = (180 - np.degrees(np.arcsin(p * speed[at])), time, "direct")
    for k in range(at + 1, len(tops)):
        if speed[k] <= speed[:k].max():
            continue
        p = 1 / speed[k]
        bottom = tops[at + 1 : k + 1]
        h_down = bottom - np.maximum(tops[at:k], depth)
        v_down = speed[at:k]
        # up from the reflector through all layers, and down from the source through those below it
        h, v = np.concatenate([tops[1 : k + 1] - tops[:k], h_down]), np.concatenate([speed[:k], v_down])
        c = np.sqrt(1 - (p * v) ** 2)
        if distance < (h * p * v / c).sum():
            continue
        time = p * distance + (h * c / v).sum()
        if time < best[1]:
            best = (np.degrees(np.arcsin(p * speed[at])), time, f"along {tops[k] / 1e3:g} km")
    return best
