# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The settings of the study's relocations, and seis's result as a table with a row for each event."""

import numpy as np
import pandas as pd
from seis import core
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd

NO = np.inf  # no cutoff
SCHEDULE = pd.DataFrame([(4, 1, .5, NO, NO, 1, .5, NO, NO, 70), (4, 1, .5, 6, NO, 1, .5, 6, NO, 70)],
                        columns=hdd.SCHEDULE.columns)
GROWCLUST = dict(max_rms=.3, fill_cc=1.,  # the catalog has no coefficient
                 settings=dict(delmax=200000, rmedmax=.2, distmax=15000, distmax2=12000))
HYPODD = dict(max_station_distance=200000, min_obs=4, schedule=SCHEDULE, solver="svd")
NO_CUTOFF = SCHEDULE.head(1).assign(n_iterations=8)


def through(n):
    """The schedule cut after n iterations."""
    before = SCHEDULE.n_iterations.cumsum().shift(fill_value=0)
    left = (n - before).clip(upper=SCHEDULE.n_iterations)
    return SCHEDULE.assign(n_iterations=left)[left > 0]


def merged(program, opts):
    """The study's options with those of one test."""
    base = GROWCLUST if program == "GrowClust" else HYPODD
    settings = base.get("settings", {}) | opts.get("settings", {})
    return base | opts | dict(settings=settings)


def relocate(program, catalog, stations, model, times, opts):
    """What the program returns, and its table: an event that was not relocated has its old origin and a reason."""
    result = (grow if program == "GrowClust" else hdd).relocate(
        catalog, stations, model, differential_times=times, **merged(program, opts))
    tables = core.to_tables(result.catalog)
    table = tables.origins.query("preferred").merge(
        tables.events[["event_id", "comments"]].rename(columns={"comments": "reason"}), on="event_id")
    table["relocated"] = table.cluster.notna()
    table["reason"] = [" ".join(r) for r in table.reason]
    return result, table[["event_id", "time", "latitude", "longitude", "depth", "horizontal_uncertainty",
                          "depth_uncertainty", "time_uncertainty", "standard_error", "relocated", "reason",
                          "cluster", "cluster_size", "n_dt_p", "n_dt_s"]]
