# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How the study runs the two programs: the settings for a mine, one table of results."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
from seis.core import proj
from seis.core.tables import to_tables

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from synthetic import call  # noqa: E402

EVENT = r"e\d{3}"
PROGRAMS = ("hypoinverse", "nonlinloc")

GRID, MARGIN, BOTTOM = 10.0, 1000.0, 2000.0  # m: NonLinLoc's travel times, and the reach of its search

#: The defaults of both are for earthquakes tens of km apart. For a mine: errors of ms, a search of
#: a few km, a start asked for at the depth of the seam, and steps that go on until they are short. rmscut takes
#: picks out that are wrong by tens of ms. Those of Hypoinverse were chosen on picks without errors.
#: seis moves a start within 200 m of a layer top to 500 m below it: from 500 to 1020 m in models with the top at 520 m.
SETTINGS = {
    "hypoinverse": dict(start_from="station", trial_depth=500.0, reading_error=0.006,
                        settings=dict(dquit=1.0, drqt=1e-5, rmscut=0.01)),
    "nonlinloc": dict(margin=MARGIN, model_uncertainty=(0.02, 0.002, 2.0), settings=dict(min_node_size=1.0)),
}


def exact_frame():
    """The frame of case.py, as seis has it."""
    return proj.Projection.from_proj("aeqd", "WGS84", *case.CENTRE)


def model_of(program, stations, layers, defaults=False):
    """What `locate` gives a program as its model. NonLinLoc's travel times are computed once."""
    if program == "hypoinverse":
        return dict(velocity_model=case.rising(layers))
    if defaults:
        return dict(velocity_model=layers)
    return dict(grids=nll.travel_time_grids(stations, layers, grid_spacing=GRID, margin=MARGIN, depth_max=BOTTOM,
                                            settings=dict(projection=exact_frame())))


def tables_of(picks):
    """Picks (event, station, phase, time, uncertainty) as seis takes them, without any origin."""
    return to_tables({
        "events": pd.DataFrame(dict(event_id=picks.event.unique())),
        "picks": pd.DataFrame(dict(event_id=picks.event, network="XX", station=picks.station, phase_hint=picks.phase,
                                   time=picks.time, uncertainty=picks.uncertainty))})


def unresolved(comments):
    """Whether a comment of the origin says that the depth is not resolved. (seis writes it at the top of
    NonLinLoc's search, and as Hypoinverse's remark "-".)"""
    return isinstance(comments, (list, tuple, np.ndarray)) and any("not resolved" in c or "remark: -" in c for c in comments)


def locate(program, tables, stations, model, delays=None, defaults=False, **changed):
    """The preferred origins (one row for each event, NaN if not located) and the arrivals.

    `model` is what `model_of` made; with `defaults` no option of the program is set. The events go in twenties, as a warning of seis names no
    more; an event is located the same alone or with others.
    """
    ids = tables.events.event_id.tolist()
    given = ({} if defaults else SETTINGS[program]) | changed | (dict(delays=delays) if delays else {})
    run = {"hypoinverse": hypo.locate, "nonlinloc": nll.locate}[program]
    rows, arrivals = [], []
    for i in range(0, len(ids), 20):
        some = ids[i:i + 20]
        part = tables.replace(events=tables.events[tables.events.event_id.isin(some)],
                              picks=tables.picks[tables.picks.event_id.isin(some)])
        out, named = call(lambda: run(part, stations, **model, **given).catalog, some, EVENT)
        origins = out.origins[out.origins.preferred].set_index("event_id").reindex(some)
        rows.append(pd.DataFrame(dict(
            event=some, time=origins.time.to_numpy(), latitude=origins.latitude.to_numpy(),
            longitude=origins.longitude.to_numpy(), depth=origins.depth.to_numpy(), rms=origins.standard_error.to_numpy(),
            phases=origins.used_phase_count.to_numpy(), depth_stated=origins.depth_uncertainty.to_numpy(),
            radius=origins.horizontal_uncertainty.to_numpy(), major=origins.max_horizontal_uncertainty.to_numpy(),
            minor=origins.min_horizontal_uncertainty.to_numpy(), azimuth=origins.azimuth_max_horizontal_uncertainty.to_numpy(),
            warnings=[named[n] for n in some], unresolved=origins.comments.map(unresolved).to_numpy(bool))))
        a = out.arrivals.merge(out.picks[["resource_id", "station"]].rename(columns={"resource_id": "pick_id"}), on="pick_id")
        arrivals.append(a[["event_id", "station", "phase", "time_residual", "time_weight"]])
    return pd.concat(rows, ignore_index=True), pd.concat(arrivals, ignore_index=True)


def station_delays(program, tables, stations, model, rounds=4, least=5):
    """Station delays as a user finds them: locate, take each station's median residual, locate
    again with it, and add what is left. (station, phase, delay) and the largest last change."""
    terms, change = {}, None
    for _ in range(rounds):
        given = [(s, p, d) for (s, p), d in terms.items()]
        _, arrivals = locate(program, tables, stations, model, delays=given)
        by = arrivals.groupby(["station", "phase"]).time_residual
        change = by.median()[by.size() >= least]
        terms = {k: terms.get(k, 0.0) + change.get(k, 0.0) for k in {*terms, *change.index}}
    return sorted((s, p, float(d)) for (s, p), d in terms.items()), float(change.abs().max())
