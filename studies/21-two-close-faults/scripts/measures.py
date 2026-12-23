# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the study measures on two relocated faults, beside the frame of synthetic.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from synthetic import errors  # noqa: E402

RUN = ["case", "model", "data", "program", "draw"]


def relative(table, events):
    """The errors of each event once the shift of its run's events as a whole, the
    median of their errors, is taken off.

    Adds to synthetic.errors: `shift_east`, `shift_north` and `shift_depth` of the run (m); and
    `across`, how far the event is from fault A at a right angle (m), after the shift is off.
    Events that were not relocated have NaN.
    """
    e = errors(table, events, case.to_xy).merge(events[["event", "fault", "x", "y", "depth"]], on="event", suffixes=("", "_true"))
    parts = ["east_error", "north_error", "depth_error"]
    e.loc[~e.relocated, parts] = np.nan
    shift = e.groupby(RUN, sort=False)[parts].transform("median")
    e[["shift_east", "shift_north", "shift_depth"]] = shift.to_numpy()
    e[parts] -= shift
    e["horizontal_error"] = np.hypot(e.east_error, e.north_error)
    found = e[["x", "y", "depth_true"]].to_numpy() + e[parts].to_numpy() - np.array(case.MIDDLE)
    return e.assign(across=found @ case.fault_axes()[2])


def ellipse_ratio(table):
    """The horizontal error divided by the stated ellipse in its direction: 1 on the ellipse."""
    turn = np.radians(table.azimuth_max_horizontal_uncertainty)
    along = table.east_error * np.sin(turn) + table.north_error * np.cos(turn)
    across = table.east_error * np.cos(turn) - table.north_error * np.sin(turn)
    return np.hypot(along / table.max_horizontal_uncertainty, across / table.min_horizontal_uncertainty)


def faults(relative_table):
    """For each run: the distance between its two faults as found (m, medians of the events of
    each), the share of events nearer to their own fault than to the other (of those relocated),
    the events lost, and those relocated outside the largest cluster."""
    def one(g):
        a, b = case.CASES[g.name[0]]
        true = case.FAULTS[b] - case.FAULTS[a]
        ok = g[g.relocated]
        on_b = ok.fault == b
        own = (ok.across - case.FAULTS[a] > true / 2) == on_b
        largest = ok.cluster.value_counts().max() if len(ok) else 0
        return pd.Series(dict(
            true_distance=true, distance=ok.across[on_b].median() - ok.across[~on_b].median(), own_fault=own.mean(),
            events=len(g), lost=len(g) - len(ok), other_clusters=len(ok) - largest,
            shift_horizontal=np.hypot(g.shift_east.iloc[0], g.shift_north.iloc[0]), shift_depth=g.shift_depth.iloc[0]))
    return relative_table.groupby(RUN, sort=False)[relative_table.columns.tolist()].apply(one).reset_index()
