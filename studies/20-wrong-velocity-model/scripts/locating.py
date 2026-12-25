# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How the study runs the two programs: the models, the settings, one table of results."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import seis
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
from seis.core import proj

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from synthetic import call  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
EVENT = r"d\d+-e\d+"

#: What the guides of the programs say for a model one trusts less.
ADVISED = {"hypoinverse": dict(reading_error=0.2), "nonlinloc": dict(model_uncertainty=(0.05, 0.1, 2.0))}

GRID = 500.0  # of the 3D model (m), NonLinLoc's default for travel times
TOP = -1500.0  # of the 3D model, above the highest station
SEARCH = 1000.0  # spacing of the search in the 3D model (m)


def exact_frame():
    """The frame of case.py, as seis has it."""
    return proj.Projection.from_proj("aeqd", "WGS84", *case.CENTRE)


def true_grid(function=case.true_velocity):
    """The 3D truth as NonLinLoc takes it: the velocity in the middle of each cell."""
    x = np.arange(-case.HALF_WIDTH, case.HALF_WIDTH + 1, GRID)
    z = np.arange(TOP, case.BOTTOM + 1, GRID)
    middle = np.stack(np.meshgrid(x, x, z, indexing="ij"), -1) + GRID / 2
    return seis.GridModel(vp=function(middle, "P"), vs=function(middle, "S"), x=x, y=x, depth=z, projection=exact_frame())


def model_of(program, stations, layers):
    """What `locate` gives a program as its model: the keywords of the call.

    NonLinLoc's travel times are computed once for all calls (the guide's advice). The search
    covers the 3D model from its top.
    """
    if layers is not None:
        tops, vp, vs = layers
        model = seis.LayeredModel(depth_min=tops, vp=vp, vs=vs)
        if program == "hypoinverse":
            return dict(velocity_model=model)
        return dict(grids=nll.travel_time_grids(stations, model, angles=True))
    n, deep = int(2 * case.HALF_WIDTH / SEARCH) + 1, int((case.BOTTOM - TOP) / SEARCH) + 1
    search = ((n, n, deep), (-case.HALF_WIDTH, -case.HALF_WIDTH, TOP), (SEARCH,) * 3)
    return dict(grids=nll.travel_time_grids(stations, true_grid(), angles=True), settings=dict(search_grid=search))


def locate(program, tables, stations, model, **settings):
    """The preferred origins of `tables` (one row for each event, NaN if not located) and arrivals.

    `model` is what `model_of` made. The events go in twenties, as a warning of seis names no
    more; an event is located the same alone or with others.
    """
    ids = tables.events.event_id.tolist()
    rows, arrivals = [], []
    for i in range(0, len(ids), 20):
        some = ids[i:i + 20]
        part = tables.replace(events=tables.events[tables.events.event_id.isin(some)],
                              picks=tables.picks[tables.picks.event_id.isin(some)])
        run = {"hypoinverse": hypo.locate, "nonlinloc": nll.locate}[program]
        out, named = call(lambda: run(part, stations, **model, **settings).catalog, names(some), EVENT)
        origins = out.origins[out.origins.preferred].set_index("event_id").reindex(some)
        rows.append(pd.DataFrame(dict(
            draw=[int(n[1:3]) for n in names(some)], event=[n[4:] for n in names(some)],
            time=origins.time.to_numpy(), latitude=origins.latitude.to_numpy(), longitude=origins.longitude.to_numpy(),
            depth=origins.depth.to_numpy(), rms=origins.standard_error.to_numpy(), gap=origins.azimuthal_gap.to_numpy(),
            phases=origins.used_phase_count.to_numpy(), depth_stated=origins.depth_uncertainty.to_numpy(),
            radius=origins.horizontal_uncertainty.to_numpy(), major=origins.max_horizontal_uncertainty.to_numpy(),
            minor=origins.min_horizontal_uncertainty.to_numpy(), azimuth=origins.azimuth_max_horizontal_uncertainty.to_numpy(),
            warnings=[named[n] for n in names(some)])))
        a = out.arrivals.merge(out.picks[["resource_id", "station"]].rename(columns={"resource_id": "pick_id"}), on="pick_id")
        arrivals.append(a[["event_id", "station", "phase", "time_residual", "time_weight"]])
    return pd.concat(rows, ignore_index=True), pd.concat(arrivals, ignore_index=True)


def names(ids):
    return [i.rsplit("/", 1)[-1] for i in ids]


def station_delays(program, tables, stations, model, rounds=4, least=5, **settings):
    """Station delays as a user finds them: locate, take each station's median residual, locate
    again with it, and add what is left. (station, phase, delay) and the largest last change."""
    terms, change = {}, None
    for _ in range(rounds):
        given = [(s, p, d) for (s, p), d in terms.items()]
        _, arrivals = locate(program, tables, stations, model, delays=given, **settings)
        by = arrivals.groupby(["station", "phase"]).time_residual
        change = by.median()[by.size() >= least]
        terms = {k: terms.get(k, 0.0) + change.get(k, 0.0) for k in {*terms, *change.index}}
    return sorted((s, p, float(d)) for (s, p), d in terms.items()), float(change.abs().max())
