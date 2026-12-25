# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalogs against the truth: which event is which, the size at which half are found, angles."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import case

TOLERANCE = 1.5  # s between the origin time of an event and that of the true one that it is
#: Errors (m) for the faults, the same for all catalogs: those that HypoDD states are far too small (its
#: guide), and with LSQR it states none.
ERRORS = {"horizontal_uncertainty": 15.0, "depth_uncertainty": 25.0}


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


def ray_times(picks, names, true):
    """When the wave of each pick arrives by the rays in the true velocities; `names` says which true event
    each `event_id` is."""
    import seis
    from seis.core.traveltime import first_arrival

    model = seis.LayeredModel(**case.TRUE_MODEL)
    of = true.iloc[names.loc[picks["event_id"]]]
    station = case.STATIONS.set_index("station").loc[picks["station"]]
    away = np.hypot(station.x.to_numpy() - of.x.to_numpy(), station.y.to_numpy() - of.y.to_numpy())
    travel = [first_arrival(model, z, d, phase)[0] for z, d, phase in zip(of.z, away, picks["phase_hint"])]
    return of.time.to_numpy() + pd.to_timedelta(np.array(travel, float), "s").to_numpy()


def places(catalog, true):
    """Errors (m) of the events that are a true one: east, north, depth."""
    t = true.iloc[catalog.true]
    x, y = case.to_xy(catalog.latitude, catalog.longitude)
    return pd.DataFrame({"east_error": x - t.x.to_numpy(), "north_error": y - t.y.to_numpy(),
                         "depth_error": catalog.depth.to_numpy() - t.z.to_numpy()}, index=catalog.index)


def moved(catalog):
    """The events that HypoDD moved."""
    return catalog[catalog.method_id.str.contains("hypodd")].reset_index(drop=True)


def moved_down(events, before):
    """How far (m) these events moved down as a group, from their places in the catalog `before`."""
    return (events.set_index("event_id").depth - before.set_index("event_id").depth).median()


def faults(catalog, true):
    """One row for each plane that `seis.catalog.fault_planes` finds in the relocated events, with the angle
    to the fault of most of its events."""
    from seis.catalog import fault_planes

    c = moved(catalog)
    found, members = fault_planes({"events": c[["event_id", "time", "latitude", "longitude", "depth"]]}, **ERRORS)
    of = members.merge(c[["event_id", "true"]], on="event_id")
    of = of[of.true >= 0].assign(plane=lambda m: true.plane.to_numpy()[m.true])
    for p in found.itertuples():
        on = of[of.plane_id == p.plane_id].plane
        fault = case.PLANES.set_index("plane").loc[on.mode()[0]]
        yield {"plane": on.mode()[0], "share_of_it": (on == on.mode()[0]).mean(), "events": p.n_events, "strike": p.strike,
               "dip": p.dip, "length": p.length, "width": p.width, "thickness": p.thickness,
               "angle": float(angle(p.strike, p.dip, fault.strike, fault.dip)), "stated_angle": p.normal_uncertainty}


def planes(catalog, true):
    """`seis.catalog.event_planes` of the relocated events, and the angle of each to the true plane of
    its event."""
    from seis.catalog import event_planes

    c = moved(catalog)
    found = event_planes({"events": c[["event_id", "time", "latitude", "longitude", "depth"]]}, max_separation=150, **ERRORS)
    found = found.merge(c[["event_id", "true"]], on="event_id")
    of = case.PLANES.set_index("plane").reindex(true.plane.to_numpy()[found.true]).reset_index()
    a = angle(found.strike, found.dip, of.strike, of.dip)
    return found.assign(plane=of.plane, angle=np.where(found.true >= 0, a, np.nan))
