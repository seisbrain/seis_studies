# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Times of the first waves in flat layers with an empty box (a mined-out panel) in them.

    first_times(layers, wave, a, b, panel)   the least time from each point of `a` to each of `b` (s),
                                             and which way it goes

Without the panel the first wave is the straight-through ray, bent at the layers, or a head wave
along the top or the bottom of a faster layer. Where all of these meet the panel, or are later, the wave
goes round it: to a point of the edge of its floor or roof, for some also up or down its side wall,
and on from there. The least time over all points of the edges is taken (Fermat's principle). Every
path that is tried is one a wave can take, so none can be too early.

The box is convex, so a shortest way touches it at its edges only.
"""

import numpy as np

STEP = 2.0  # m, between the points that are tried on the edges
SHIFT = 40.0  # m: a way up a side wall leans by no more than this along it


def _slices(tops, za, zb):
    """Thickness of each layer between two depths."""
    low, high = min(za, zb), max(za, zb)
    base = np.r_[tops[1:], np.inf]
    return np.clip(np.minimum(base, high) - np.maximum(tops, low), 0.0, None)


def _straight(tops, v, za, zb, h):
    """Time and slowness along the ground of the ray straight through, for horizontal distances h."""
    d = _slices(tops, za, zb)
    used = d > 0
    if not used.any():
        speed = v[np.searchsorted(tops, za, "right") - 1]
        return h / speed, np.full(h.shape, 1 / speed)
    d, w = d[used], v[used]
    r = (w / w.max())[:, None]
    d, w, u = d[:, None], w[:, None], h / d.sum()  # u: tangent of the angle in the fastest layer
    for _ in range(60):  # Newton; it rises to the answer from below, as the distance is concave in u
        root = np.sqrt(1 + u**2 * (1 - r**2))
        distance, slope = (d * r * u / root).sum(0), (d * r / root**3).sum(0)
        change = (h - distance) / slope
        u = u + change
        if np.all(np.abs(change) <= 1e-13 * (1 + u)):
            break
    p = u / np.sqrt(1 + u**2) / w.max()
    return (d / (w * np.sqrt(1 - (p * w) ** 2))).sum(0), p


def _offset(tops, v, za, zb, p):
    """Horizontal distance that a ray of slowness p gains between two depths."""
    d = _slices(tops, za, zb)
    used = d > 0
    if not used.any():
        return np.zeros(np.shape(p))
    d, w = d[used, None], v[used, None]
    return (d * p * w / np.sqrt(1 - (p * w) ** 2)).sum(0)


def _meets(start, way, h, near, far, panel):
    """Whether the piece of a ray from the horizontal distance `near` to `far` crosses the panel."""
    enter, leave = np.minimum(near, far), np.maximum(near, far)
    for axis, half in ((0, panel["half_x"]), (1, panel["half_y"])):
        s, w = start[axis], way[axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            one, two = (-half - s) / w, (half - s) / w
        level = np.abs(w) < 1e-12  # it stays on one side of this pair of walls, or between them
        outside = np.where(np.abs(s) < half - 1e-6, -np.inf, np.inf)
        enter = np.maximum(enter, np.where(level, outside, np.minimum(one, two)))
        leave = np.minimum(leave, np.where(level, np.inf, np.maximum(one, two)))
    # (a piece straight up or down gains no distance: is its middle in the panel?)
    middle = np.asarray(start) + way * (near + far) / 2
    inside = (np.abs(middle[0]) < panel["half_x"] - 1e-6) & (np.abs(middle[1]) < panel["half_y"] - 1e-6)
    return (leave - enter > 1e-6 * (1 + h)) | inside


def _legs(tops, v, a, b, panel):
    """The least time from the point a to each of the points b (n, 3) without going round the panel;
    inf where every such ray would cross it. Also whether it is a head wave."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out, head = np.full(len(b), np.inf), np.zeros(len(b), bool)
    for zb in np.unique(b[:, 2]):
        rows = np.flatnonzero(b[:, 2] == zb)
        za, step = a[2], (b[rows, :2] - a[:2]).T
        h = np.hypot(*step)
        with np.errstate(divide="ignore", invalid="ignore"):
            way = np.where(h > 0, step / h, 0.0)

        def blocked(z1, z2, p, from_a=True):
            """The leg between the depths z1 (its end) and z2, by the part of it between roof and floor."""
            if panel is None:
                return np.zeros(len(rows), bool)
            low, high = max(min(z1, z2), panel["roof"]), min(max(z1, z2), panel["floor"])
            if low > high or (low == high and z1 != z2):
                return np.zeros(len(rows), bool)
            if z1 == z2:  # level: along the roof or the floor it may go
                if z1 in (panel["roof"], panel["floor"]):
                    return np.zeros(len(rows), bool)
                near, far = 0 * h, h
            else:
                near, far = (_offset(tops, v, z1, z, p) for z in ((low, high) if z1 < z2 else (high, low)))
            start = a[:2, None] if from_a else b[rows, :2].T
            return _meets(np.broadcast_to(start, (2, len(rows))), way if from_a else -way, h, near, far, panel)

        t, p = _straight(tops, v, za, zb, h)
        t = np.where(blocked(za, zb, p), np.inf, t)
        kind = np.zeros(len(rows), bool)
        for i in range(1, len(tops)):
            for speed, beyond in ((v[i], max(za, zb) <= tops[i]), (v[i - 1], min(za, zb) >= tops[i])):
                if not beyond:
                    continue
                legs = [_slices(tops, z, tops[i]) for z in (za, zb)]
                if any((v[d > 0] >= speed).any() for d in legs):
                    continue
                p = 1 / speed
                time = h * p + sum((d[d > 0] * np.sqrt(1 / v[d > 0] ** 2 - p**2)).sum() for d in legs)
                least = sum(_offset(tops, v, z, tops[i], np.array([p]))[0] for z in (za, zb))
                bad = (h < least) | blocked(za, tops[i], p) | blocked(zb, tops[i], p, from_a=False)
                time = np.where(bad, np.inf, time)
                kind, t = np.where(time < t, True, kind), np.minimum(time, t)
        out[rows], head[rows] = t, kind
    return out, head


def outline(panel, step=STEP, section=False):
    """Points on the edges of the panel: (sides, points along it, 3), x and y and 0; in a section
    along x the panel has no end across it, and each side is one point."""
    x, y = panel["half_x"], panel["half_y"]
    if section:
        return np.array([[[-x, 0.0, 0.0]], [[x, 0.0, 0.0]]])
    s = np.linspace(-1, 1, 2 * int(np.ceil(max(x, y) / step)) + 1)
    one = np.ones_like(s)
    return np.array([np.stack(c, -1) for c in (
        (s * x, -y * one, 0 * s), (x * one, s * y, 0 * s), (s * x, y * one, 0 * s), (-x * one, s * y, 0 * s))])


def first_times(layers, wave, a, b, panel=None, *, step=STEP, section=False):
    """Least times (s) from each of the points a (n, 3) to each of b (m, 3): x, y, depth.

    `layers` has depth, vp and vs; `wave` is "P" or "S". Returns the times and the ways, both (n, m):
    "straight", "head" (head wave) or "round" (round the edge of the panel).
    """
    tops, v = layers.depth_min.to_numpy(float), layers["v" + wave.lower()].to_numpy(float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if section and panel is not None:
        panel = panel | dict(half_y=1e9)
    direct = [_legs(tops, v, p, b, panel) for p in a]
    times = np.array([t for t, _ in direct])
    ways = np.where([k for _, k in direct], "head", "straight").astype(object)
    if panel is None:
        return times, ways
    edge = outline(panel, step, section)
    sides, n, _ = edge.shape
    wall = v[np.searchsorted(tops, panel["roof"], "right") - 1]
    height = panel["floor"] - panel["roof"]
    levels = np.concatenate([(edge + [0, 0, z]).reshape(-1, 3) for z in (panel["roof"], panel["floor"])])
    to = np.array([_legs(tops, v, p, levels, panel)[0] for p in a]).reshape(len(a), 2, sides, n)
    on = np.array([_legs(tops, v, p, levels, panel)[0] for p in b]).reshape(len(b), 2, sides, n)
    gap = np.linalg.norm(edge[0, 1] - edge[0, 0]) if n > 1 else 1.0
    most = int(SHIFT / gap) if n > 1 else 0
    for i in range(len(a)):
        for j in range(len(b)):
            best = (to[i] + on[j]).min()
            for up in (0, 1):  # by the wall from floor to roof or down it
                for k in range(-most, most + 1):
                    first = to[i, up][:, max(0, -k):n - max(0, k)]
                    then = on[j, 1 - up][:, max(0, k):n - max(0, -k)]
                    best = min(best, (first + then).min() + np.hypot(height, k * gap) / wall)
            if best < times[i, j] - 1e-9:
                times[i, j], ways[i, j] = best, "round"
    return times, ways
