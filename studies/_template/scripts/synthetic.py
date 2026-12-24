# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The frame of the synthetic studies: results against a known truth, the same way in each.

    errors(located, truth, to_xy)     how far off each event is: east, north, depth (m), time (s)
    accuracy(table, by)               median, worst tenth, bias and scatter of each group
    coverage(table, ratio, by)        the share of events inside the stated error, and its range
    warned(table, wrong, by)          how many wrong events had a warning, and how many right ones
    call(function, events)            a call of seis, with the warnings that name each event

A table has one row for each event and draw of the noise, with the columns `event` (the same in
all draws), `draw` and those named in `by`. An event that was not located has NaN as its errors:
it counts in `events`, not in the medians.
"""

import re
import warnings

import numpy as np
import pandas as pd

RESAMPLES = 1000  # of the events, for the ranges


def errors(located, truth, to_xy):
    """`located` (latitude, longitude, depth, time) less `truth` (x, y, depth, time), on `event`."""
    t = truth.set_index("event").loc[located["event"]]
    x, y = to_xy(located.latitude, located.longitude)
    east, north = x - t.x.to_numpy(), y - t.y.to_numpy()
    return located.assign(
        east_error=east, north_error=north, horizontal_error=np.hypot(east, north),
        depth_error=located.depth.to_numpy() - t.depth.to_numpy(),
        time_error=(pd.to_datetime(located.time) - pd.to_datetime(t.time).to_numpy()).dt.total_seconds())


def accuracy(table, by):
    """For each group of `by`, of the located events:

    horizontal and depth: the median error and the error that the worst tenth exceeds;
    bias: the mean shift of all events and draws, horizontally (length and azimuth) and in depth
    (positive: too deep); scatter: the standard deviation of an event's depth, or of its east and
    north together, from one draw of the noise to the next.
    """
    def one(g):
        ok = g[g.horizontal_error.notna()]
        e, n = ok.east_error.mean(), ok.north_error.mean()
        within = ok.groupby("event")[["east_error", "north_error", "depth_error"]].var()
        depth = ok.depth_error.abs()
        return pd.Series({
            "events": len(g), "located": len(ok),
            "horizontal_median": ok.horizontal_error.median(), "horizontal_worst_tenth": ok.horizontal_error.quantile(0.9),
            "depth_median": depth.median(), "depth_worst_tenth": depth.quantile(0.9),
            "horizontal_bias": np.hypot(e, n), "bias_azimuth": np.degrees(np.arctan2(e, n)) % 360,
            "depth_bias": ok.depth_error.mean(),
            "horizontal_scatter": np.sqrt((within.east_error + within.north_error).mean()),
            "depth_scatter": np.sqrt(within.depth_error.mean())})
    out = table.groupby(by, sort=False)[table.columns.tolist()].apply(one).reset_index()
    return out.astype({"events": int, "located": int})


def number(table, by):
    """The same for a single number, such as a magnitude, from the column `error` (found less
    true; NaN where nothing was found): the median error, the error that the worst tenth exceeds,
    the mean of all (bias), and the scatter from one draw of the noise to the next."""
    def one(g):
        ok = g[g.error.notna()]
        return pd.Series({
            "events": len(g), "found": len(ok), "median": ok.error.abs().median(), "worst_tenth": ok.error.abs().quantile(0.9),
            "bias": ok.error.mean(), "scatter": np.sqrt(ok.groupby("event").error.var().mean())})
    out = table.groupby(by, sort=False)[table.columns.tolist()].apply(one).reset_index()
    return out.astype({"events": int, "found": int})


def coverage(table, ratio, by, seed=0):
    """The share of located events whose truth is inside the stated error, with the 95 % range of
    the share when other events are taken: whole events with all their draws, as those of one
    event are alike. `ratio` is a column of the error divided by the stated error, NaN where none
    is stated; `needed` is the factor by which the stated errors would have to grow to hold 68 %.
    """
    rng = np.random.default_rng(seed)

    def one(g):
        ok = g[g[ratio].notna()]
        each = (ok[ratio] <= 1).astype(float).groupby(ok.event).agg(["sum", "size"]).to_numpy()
        low = high = np.nan
        if len(each) > 1:
            s = each[rng.integers(0, len(each), (RESAMPLES, len(each)))].sum(1)
            low, high = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
        share = each[:, 0].sum() / each[:, 1].sum() if len(each) else np.nan
        return pd.Series({"stated": len(ok), "share": share, "low": low, "high": high, "needed": ok[ratio].quantile(0.68)})
    return table.groupby(by, sort=False)[table.columns.tolist()].apply(one).reset_index()


def warned(table, wrong, by):
    """Of the located events that are `wrong` (a column of booleans), and of the others: how many
    there are and how many a warning named (the column `warnings`, a text, empty without one)."""
    ok = table[table.horizontal_error.notna()]
    named = ok.warnings.ne("")
    counts = {"wrong": ok[wrong], "wrong_warned": ok[wrong] & named, "right": ~ok[wrong], "right_warned": ~ok[wrong] & named}
    return ok.assign(**counts).groupby(by, sort=False)[list(counts)].sum().reset_index()


def call(function, events, pattern):
    """`function()` and {event: "Warning1 Warning2"} of the seis warnings that name each event.

    `events` are at most 20, as a warning of seis names no more; `pattern` finds an event's id.
    """
    if len(events) > 20:
        raise ValueError(f"{len(events)} events: a warning names 20 at most")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    named = {e: set() for e in events}
    for w in caught:
        for e in re.findall(pattern, str(w.message)):
            named[e].add(w.category.__name__)
    return result, {e: " ".join(sorted(v)) for e, v in named.items()}
