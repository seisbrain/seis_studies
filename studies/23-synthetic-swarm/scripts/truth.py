# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalogs against the truth: which event is which, the size at which half are found, angles."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import case

TOLERANCE = 1.5  # s between the origin time of an event and that of the true one that it is


def truth(draw):
    """The true events of a draw; the baseline, 0, has those of draw 1."""
    table = pd.read_csv(case.STUDY / "results" / "truth.csv", parse_dates=["time"], keep_default_na=False)
    return table[table.draw == max(draw, 1)].reset_index(drop=True)


def matched(catalog, true):
    """The catalog with the row of the true event that each one is (`true`), -1 for none: the
    closest pairs in time first, and each true event once."""
    apart = np.abs(catalog.time.to_numpy()[:, None] - true.time.to_numpy()) / np.timedelta64(1, "s")
    of, taken = np.full(len(catalog), -1), set()
    for i, j in zip(*np.unravel_index(np.argsort(apart, axis=None, kind="stable"), apart.shape)):
        if apart[i, j] > TOLERANCE:
            break
        if of[i] < 0 and j not in taken:
            of[i] = j
            taken.add(j)
    nearest = [np.abs((t - true.time.to_numpy()) / np.timedelta64(1, "s")).min() for t in catalog.time.to_numpy()]
    return catalog.assign(true=of, nearest=nearest)


def half_found(magnitude, found):
    """The magnitude at which half of the events are found: a logistic curve by maximum likelihood."""
    def misfit(p):
        z = (magnitude - p[0]) * np.exp(p[1])
        return np.sum(np.where(found, np.logaddexp(0, -z), np.logaddexp(0, z)))
    start = np.quantile(magnitude, 1 - np.mean(found))  # as many events are larger as were found
    return float(minimize(misfit, [start, 1.5], method="Nelder-Mead").x[0])


def normals(strike, dip):
    """Of planes: north, east, up."""
    s, d = np.radians(np.asarray(strike, float)), np.radians(np.asarray(dip, float))
    return np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), np.cos(d)])


def angle(strike, dip, other_strike, other_dip):
    """Degrees between the planes."""
    dot = np.abs((normals(strike, dip) * normals(other_strike, other_dip)).sum(axis=0))
    return np.degrees(np.arccos(np.clip(dot, 0, 1)))


def places(catalog, true):
    """Errors (m) of the events that are a true one: east, north, depth."""
    t = true.iloc[catalog.true]
    x, y = case.to_xy(catalog.latitude, catalog.longitude)
    return pd.DataFrame({"east_error": x - t.x.to_numpy(), "north_error": y - t.y.to_numpy(),
                         "depth_error": catalog.depth.to_numpy() - t.z.to_numpy()}, index=catalog.index)


def planes(catalog, true, max_separation=150, horizontal_uncertainty=15, depth_uncertainty=25):
    """`seis.catalog.event_planes` of the relocated events, and the angle of each to the true plane of
    its event. The errors are given: those that HypoDD states are far too small (its guide)."""
    from seis.catalog import event_planes

    moved = catalog[catalog.method_id.str.contains("hypodd")]
    events = moved[["event_id", "time", "latitude", "longitude", "depth"]]
    found = event_planes({"events": events}, max_separation=max_separation, horizontal_uncertainty=horizontal_uncertainty,
                         depth_uncertainty=depth_uncertainty)
    found = found.merge(moved[["event_id", "true"]], on="event_id")
    of = case.PLANES.set_index("plane").reindex(true.plane.to_numpy()[found.true]).reset_index()
    a = angle(found.strike, found.dip, of.strike, of.dip)
    return found.assign(plane=of.plane, angle=np.where(found.true >= 0, a, np.nan))
