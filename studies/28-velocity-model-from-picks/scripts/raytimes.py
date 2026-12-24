# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""First-arrival times through a smooth 3D model: ttcrpy's rays, refined.

ttcrpy (Giroux, 2021) finds the first arrival at every point on a grid by fast sweeping, and the
ray it takes. On a grid coarse enough to be quick its times are tens of milliseconds off. So each
ray is then moved to the path of least time near it (Fermat's principle) in the model itself,
without a grid, and the time is the integral of the slowness along that path. The grid decides
which way the wave goes; the path decides how long it takes.

A path near a later arrival would stay with it. So each time is found from several starts, the
rays of two grids and the straight line, and the least counts.
"""

import numpy as np
from scipy.optimize import minimize
from ttcrpy import rgrid


def _resample(ray, n):
    """`ray` with n equal segments."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ray, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, d[-1], n + 1), d, c) for c in ray.T], -1)


def _gradient(f, p, h=1.0):
    return np.stack([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(3)], -1)


def _time(paths, slowness):
    """Time along each path (n, points, 3), by Simpson's rule on each segment."""
    a, b = paths[:, :-1], paths[:, 1:]
    length = np.linalg.norm(b - a, axis=2)
    return (length * (slowness(a) + 4 * slowness((a + b) / 2) + slowness(b)) / 6).sum(1)


def _least_time(paths, slowness, iterations):
    """The paths, ends held, moved to the least time near them."""
    ends, inner = paths.copy(), paths[:, 1:-1].shape

    def total(q):
        p = ends.copy()
        p[:, 1:-1] = q.reshape(inner) * 1e3
        a, b = p[:, :-1], p[:, 1:]
        middle, step = (a + b) / 2, b - a
        length = np.linalg.norm(step, axis=2)
        s = slowness(p)
        mean = ((s[:, :-1] + 4 * slowness(middle) + s[:, 1:]) / 6)[..., None]
        ds, dm = _gradient(slowness, p), _gradient(slowness, middle)
        along, weight = step / length[..., None], length[..., None] / 6
        g = np.zeros_like(p)
        g[:, :-1] += -mean * along + weight * (ds[:, :-1] + 2 * dm)
        g[:, 1:] += mean * along + weight * (ds[:, 1:] + 2 * dm)
        return (length * mean[..., 0]).sum(), g[:, 1:-1].ravel() * 1e3

    best = minimize(total, paths[:, 1:-1].ravel() / 1e3, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=iterations, maxfun=2 * iterations, ftol=1e-14, gtol=1e-8))
    out = ends.copy()
    out[:, 1:-1] = best.x.reshape(inner) * 1e3
    return out


def from_starts(velocity, stations, events, *, half_width, bottom, spacings, threads=1):
    """Times (s), (stations, events), of the path of least time from each start: {start: times}.

    The starts are the rays of ttcrpy on a grid of each of `spacings` (m), and the straight line.
    "ttcrpy <spacing> m, not moved" holds ttcrpy's own times, for comparison. `velocity(p)` gives
    m/s at points (..., 3); `stations` and `events` are (n, 3) in m. The waves start at the
    stations, which are fewer: the time is the same both ways.
    """
    n, m = len(stations), len(events)
    source = np.repeat(np.asarray(stations, float), m, axis=0)
    receiver = np.tile(np.asarray(events, float), (n, 1))

    def slowness(p):
        return 1 / velocity(p)

    def moved(paths):
        paths[:, 0], paths[:, -1] = source, receiver
        for segments, iterations in ((16, 200), (64, 600)):
            paths = np.stack([_resample(p, segments) for p in paths])
            paths = np.concatenate([_least_time(p, slowness, iterations) for p in np.array_split(paths, n)])
        return _time(paths, slowness).reshape(n, m)

    out = {}
    for spacing in spacings:
        x = np.arange(-half_width - 4e3, half_width + 4e3 + 1, spacing) / 1e3  # km, as ttcrpy likes
        z = np.arange(-3e3, bottom + 2e3 + 1, spacing) / 1e3
        points = np.stack(np.meshgrid(x, x, z, indexing="ij"), -1) * 1e3
        grid = rgrid.Grid3d(x, x, z, n_threads=threads, cell_slowness=False, method="FSM")
        grid.set_slowness(1e3 / velocity(points))
        on_grid, rays = grid.raytrace(source / 1e3, receiver / 1e3, return_rays=True)
        paths = np.stack([_resample(np.asarray(r) * 1e3, 16) for r in rays])
        back = np.linalg.norm(paths[:, 0] - source, axis=1) > np.linalg.norm(paths[:, -1] - source, axis=1)
        paths[back] = paths[back, ::-1]
        out[f"ttcrpy {spacing:g} m"] = moved(paths)
        out[f"ttcrpy {spacing:g} m, not moved"] = np.asarray(on_grid).reshape(n, m)
    out["straight line"] = moved(source[:, None] + np.linspace(0, 1, 17)[None, :, None] * (receiver - source)[:, None])
    return out
