# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How far apart mechanisms, planes and stresses are, in degrees. Our own, not seis's."""

import numpy as np


def vectors(strike, dip, rake):
    """Unit normals and slips (n, 3), north, east and down."""
    s, d, r = np.radians(np.array([strike, dip, rake], float))
    normal = np.stack([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)], -1)
    slip = np.stack([np.cos(r) * np.cos(s) + np.cos(d) * np.sin(r) * np.sin(s),
                     np.cos(r) * np.sin(s) - np.cos(d) * np.sin(r) * np.cos(s), -np.sin(r) * np.sin(d)], -1)
    return normal, slip


def kagan(a, b):
    """The smallest rotation that turns the double couples `a` into `b` (strike, dip, rake each)."""
    frames = []
    for m in (a, b):
        n, u = vectors(*m)
        t, p = (n + u) / np.sqrt(2), (n - u) / np.sqrt(2)
        frames.append(np.stack([t, p, np.cross(t, p)], -1))
    turn = np.einsum("nij,nik->njk", *frames)  # from the axes of the one to those of the other
    d = np.stack([turn[:, k, k] for k in range(3)], -1)
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # the axes have no sense
    return np.degrees(np.arccos(np.clip(((d @ signs.T).max(1) - 1) / 2, -1, 1)))


def to_true_plane(a, b):
    """The angle between the plane of `a` and the nearer of the two nodal planes of `b`."""
    n = vectors(*a)[0]
    return np.degrees(np.arccos(np.clip(np.max([np.abs((n * v).sum(-1)) for v in vectors(*b)], axis=0), 0, 1)))


def directions(azimuth, plunge):
    """Unit vectors (north, east, down) of axes."""
    a, p = np.radians(np.asarray(azimuth, float)), np.radians(np.asarray(plunge, float))
    return np.stack([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)], -1)


def between(a, b):
    """The angles between axes, given as unit vectors; an axis has no sense."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def turned(a, b):
    """From direction `b` to direction `a`, clockwise, of lines without a sense (-90 to 90)."""
    return (np.asarray(a, float) - b + 90) % 180 - 90
