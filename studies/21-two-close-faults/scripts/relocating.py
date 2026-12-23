# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How the study runs the programs: first locations, differential times, relocation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
from seis import locate
from seis.core import velocity

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

PROGRAMS = ("hypodd", "growclust")
#: The settings with which each program states errors.
STATING = {"hypodd": dict(solver="svd"), "growclust": dict(n_bootstrap=100, seed=1)}


def layered(name):
    return velocity.layered_model(*case.given_models()[name])


def first_locations(tables, stations, model):
    """The events located one by one by Hypoinverse, with its defaults."""
    return hypo.locate(tables, stations, model)


def some_of(tables, faults, events):
    """The events of `tables` that lie on `faults`."""
    names = set(events.event[events.fault.isin(faults)])
    keep = [i for i in tables.events.event_id if i.rsplit("-", 1)[-1] in names]
    return tables.replace(**{k: t[t.event_id.isin(keep)] for k, t in tables.as_dict().items()})


def measured_delays(delays, located, number):
    """The delays of draw `number` as seis's correlation gives them: differences of travel times
    from the origin times of the first locations."""
    origins = located.origins[located.origins.preferred].set_index("event_id").time
    origins = (origins - origins.min()).dt.total_seconds()
    ids = [f"smi:local/d{number:02d}-" + delays[c] for c in ("event_1", "event_2")]
    both = ids[0].isin(origins.index) & ids[1].isin(origins.index)
    out = pd.DataFrame(dict(event_id_1=ids[0], event_id_2=ids[1], network="XX", station=delays.station, location="",
                            channel=delays.phase.map({"P": "HHZ", "S": "HHN"}), phase=delays.phase, cc=delays.cc, weight=delays.cc**2, kind="cc"))[both]
    dt = delays.difference[both].to_numpy() - origins.loc[out.event_id_1].to_numpy() + origins.loc[out.event_id_2].to_numpy()
    return out.assign(dt=dt)


def relocate(program, located, stations, model, delays=None, **settings):
    """One row for each event, by the guide of each program: with the pick times it pairs
    itself, and with `delays` too if given."""
    if program == "hypodd":
        times = hdd.ph2dt_differential_times(located, stations)
        times = times if delays is None else pd.concat([times, delays], ignore_index=True)
        return hdd.relocate_tables(located, stations, model, differential_times=times, **settings)
    times = locate.catalog_differential_times(located)
    if delays is not None:  # the coefficients alone say which events are joined first
        times = pd.concat([times.assign(cc=0.0), delays], ignore_index=True)
    return grow.relocate_tables(locate.events_table(located), stations, model, differential_times=times, **settings)


def rows(table, **labels):
    """The columns the study keeps, of a table of either program."""
    stated = {c: table[c].to_numpy() if c in table else np.nan for c in ("horizontal_uncertainty", "depth_uncertainty")}
    names = table.event_id.str.rsplit("/", n=1).str[-1]
    return pd.DataFrame(dict(labels, draw=names.str[1:3].astype(int).to_numpy(), event=names.str[4:].to_numpy(),
                             latitude=table.latitude.to_numpy(), longitude=table.longitude.to_numpy(), depth=table.depth.to_numpy(),
                             time=table.time.to_numpy(), relocated=table.relocated.to_numpy(bool),
                             cluster=table.cluster.to_numpy(), **stated))


def start_rows(located, **labels):
    """The same for the first locations."""
    table = located.origins[located.origins.preferred]
    return rows(table.assign(relocated=table.depth.notna(), cluster=0)[
        ["event_id", "latitude", "longitude", "depth", "time", "relocated", "cluster"]], **labels)
