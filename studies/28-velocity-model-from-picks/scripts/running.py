# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How the study calls seis: locations, the user's choice of events, the inversion."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import seis
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
from seis import locate
from seis.core import proj
from seis.core.tables import to_tables

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
GRID = 500.0  # of the 3D model (m), NonLinLoc's default for travel times
TOP = -1500.0  # of the 3D model, above the highest station
VELOCITY, DELAY = 0.1, 0.3  # the default uncertainties of the inversion: a part of the velocity, and s


def layers(vp, vs):
    return seis.LayeredModel(depth_min=case.TOPS, vp=vp, vs=vs)


def exact_frame():
    """The frame of case.py, as seis has it."""
    return proj.Projection.from_proj("aeqd", "WGS84", *case.CENTRE)


def true_grid():
    """The 3D truth as NonLinLoc takes it: the velocity in the middle of each cell."""
    x = np.arange(-case.HALF_WIDTH, case.HALF_WIDTH + 1, GRID)
    z = np.arange(TOP, case.BOTTOM + 1, GRID)
    middle = np.stack(np.meshgrid(x, x, z, indexing="ij"), -1) + GRID / 2
    return seis.GridModel(x=x, y=x, depth=z, projection=exact_frame(),
                          vp=case.true_velocity(middle, "P"), vs=case.true_velocity(middle, "S"))


def tables(picks, events):
    """The picks of `events` (ids) as a catalog without origins."""
    picks = picks[picks.event_id.isin(events)]
    return to_tables({"events": pd.DataFrame(dict(event_id=picks.event_id.unique())), "picks": picks})


def read_picks(earth, draw):
    return pd.read_csv(STUDY / "data" / "picks" / f"{earth}-{draw:02d}.csv", parse_dates=["time"])


def quietly(function, *args, **kw):
    """What a call of seis returns, and the names of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = function(*args, **kw)
    return out, " ".join(sorted({w.category.__name__ for w in caught}))


def origins(catalog):
    """The preferred origins, one row for each event (NaN if not located)."""
    o = catalog.origins[catalog.origins.preferred].set_index("event_id").reindex(catalog.events.event_id)
    return pd.DataFrame(dict(
        event=o.index, time=o.time.to_numpy(), latitude=o.latitude.to_numpy(), longitude=o.longitude.to_numpy(),
        depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(), gap=o.azimuthal_gap.to_numpy(),
        phases=o.used_phase_count.to_numpy(), depth_stated=o.depth_uncertainty.to_numpy(),
        radius=o.horizontal_uncertainty.to_numpy(), major=o.max_horizontal_uncertainty.to_numpy(),
        minor=o.min_horizontal_uncertainty.to_numpy(), azimuth=o.azimuth_max_horizontal_uncertainty.to_numpy()))


def chosen(catalog):
    """The events a user takes for a velocity model: enough picks, and stations all round."""
    o = origins(catalog)
    return o.event[(o.phases >= case.FEWEST_PICKS) & (o.gap < case.WIDEST_GAP)].tolist()


def invert(catalog, stations, model, **options):
    """What `invert_velocity_model` gives, and a row on the run."""
    found, warned = quietly(locate.invert_velocity_model, catalog, stations, model, **options)
    about = found.layers.attrs
    row = dict(events=catalog.events.event_id.nunique(), picks=len(found.fit), p_unexplained=about["p_time_uncertainty"],
               s_unexplained=about["s_time_uncertainty"], converged=about["converged"], warnings=warned)
    return found, row


def total(found, first, own, extra):
    """The sum that `invert_velocity_model` minimises (seis's page "About velocity models" has it), of one
    of its results: the misfit of the picks, and how far velocities and delays are from what was said of them,
    `first` being the start model.

    Runs can be compared if the picks have the same uncertainties in all: `own`, that of each pick (s,
    by its id), and `extra`, what the layers cannot explain (s, by phase), taken from one of the runs. A
    pick farther off than 3 of these counts as the function counts it, with a third of its residual.
    """
    fit, start = found.fit, first.to_frame()
    doubt = np.hypot(own.reindex(fit.pick_id).to_numpy(), fit.phase.map(extra).to_numpy())
    z = (fit.residual / doubt).abs().to_numpy()
    picks = np.where(z <= 3, z**2, 9 + 18 * np.log(np.maximum(z, 3) / 3)).sum()
    layers = sum(((np.log(found.layers[v] / start[v]) / VELOCITY) ** 2).sum() for v in ("vp", "vs"))
    return picks + layers + ((found.delays[["p_delay", "s_delay"]] / DELAY) ** 2).sum(axis=None)


def error_ratios(table):
    """The true errors over the stated ones, `epicentre_ratio` (over Hypoinverse's radius or NonLinLoc's
    ellipse) and `depth_ratio`: up to 1, the truth is inside."""
    turn = np.radians(table.azimuth)
    along = table.east_error * np.sin(turn) + table.north_error * np.cos(turn)
    across = table.east_error * np.cos(turn) - table.north_error * np.sin(turn)
    ellipse = np.hypot(along / table.major, across / table.minor)
    return table.assign(epicentre_ratio=ellipse.where(table.program != "hypoinverse", table.horizontal_error / table.radius),
                        depth_ratio=table.depth_error.abs() / table.depth_stated)


def locate_with(program, catalog, stations, model, delays=None):
    """The origins by `program`; `model` is a model of layers, or NonLinLoc's travel-time grids."""
    if program == "hypoinverse":
        out, _ = quietly(hypo.locate, catalog, stations, model, delays=delays)
    else:
        out, _ = quietly(nll.locate, catalog, stations, grids=model, delays=delays)
    return origins(out.catalog)


def input_of(program, stations, model):
    """NonLinLoc's travel times are computed once for all calls with a model (the guide's advice)."""
    return model if program == "hypoinverse" else nll.travel_time_grids(stations, model)
