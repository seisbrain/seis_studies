# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records, the stations, the models and the operator's events, as the scripts take them."""

import numpy as np
import pandas as pd
import seis
import seis.io as sio
from case import DATA, FULL, KEEP, M_LAT, M_LON, MEASURED, NATIONAL, OUT, SAME, SHIFTS, span
from others import PUBLISHED_MODEL
from seis import core, source
from seis.core import velocity


def files(day):
    """The day's record files by station, those of stations without records left out."""
    return {f.stem: f for f in sorted((DATA / "records" / day).glob("*.mseed")) if f.stat().st_size > 0}


def read(day, station):
    """A station's records of the day, joined where files or records follow each other."""
    return seis.spool(files(day)[station]).chunk(time=None).select(time=span(day)).load()


def stations():
    """A row for each station near Hengill, at its first channel."""
    table = core.channel_table(seis.read_inventory(DATA / "stations.xml"))
    near = table.network.isin(["2C", "OR"]) | table.station.isin(NATIONAL)
    return table[near].drop_duplicates(["network", "station"]).reset_index(drop=True)


def model():
    """The published model, as printed."""
    return velocity.layered_model(*(PUBLISHED_MODEL[c].to_numpy() for c in ("depth", "vp", "vs")))


def model_from_the_stations(places):
    """The published model from the stations' mean height down.

    Hypoinverse hangs the top of a model at the height of the stations, whatever depth the model gives it. The
    published one starts 1,000 m above the sea, and the stations are at 300 m: without this cut every layer would be
    700 m too deep."""
    m, top = model(), -places.elevation.mean()
    first = int(np.searchsorted(m.depth, top, side="right")) - 1
    m = m.iloc[first:].reset_index(drop=True)
    m.loc[0, "depth"] = top
    return velocity.layered_model(*(m[c].to_numpy() for c in ("depth", "vp", "vs")))


def picks(day, picker):
    return pd.read_parquet(MEASURED / "picks" / f"{day}.parquet").query("picker == @picker").reset_index(drop=True)


def origins(tables):
    """The preferred origins, in order of time."""
    return tables.origins.query("preferred").sort_values("time").reset_index(drop=True)


def operator(day):
    """The operator's events of the day, with their picks."""
    events = sio.read_events(DATA / "catalogs" / day / "ISOR_manual.xml")
    inside = origins(events)
    begin, end = span(day)
    return events.select(event_ids=list(inside[(inside.time >= begin) & (inside.time < end)].event_id))


def published(day, name):
    """The events of a published automatic catalog, as origins (m)."""
    t = pd.read_csv(DATA / "catalogs" / day / f"{name}.text", sep="|")
    t = pd.DataFrame({"event_id": t["#EventID"], "time": pd.to_datetime(t.Time), "latitude": t.Latitude,
                      "longitude": t.Longitude, "depth": 1000 * t["Depth/km"], "magnitude": t.Magnitude})
    begin, end = span(day)
    return t[(t.time >= begin) & (t.time < end)].sort_values("time").reset_index(drop=True)


def windows(day, times):
    """The records around the events at `times`, station by station, as they were recorded. Of a window in which one
    of a station's channels is clipped, none is kept."""
    ends = pd.DataFrame({"a": times + pd.Timedelta(KEEP[0], "s"), "b": times + pd.Timedelta(KEEP[1], "s")}).sort_values("a")
    apart = (ends.a > ends.b.cummax().shift()).cumsum()  # windows that overlap become one
    ends = ends.groupby(apart).agg(a=("a", "min"), b=("b", "max"))
    for station in files(day):
        waveforms = read(day, station)
        out = []
        for a, b in ends.itertuples(index=False):
            cut = waveforms.select(time=(a, b))
            if len(cut) and not source.clipped_traces(cut, full_scale=FULL).clipped.any():
                out += list(cut)
        if out:
            yield station, seis.Spool(out)


def seconds(a, b):
    """Times of `a` (rows) less those of `b` (columns), in s."""
    return (a.to_numpy()[:, None] - b.to_numpy()[None, :]) / np.timedelta64(1, "s")


def apart(a, b):
    """The distance of the epicentres of `a` (rows) and `b` (columns), in m."""
    return np.hypot((a.latitude.to_numpy()[:, None] - b.latitude.to_numpy()[None, :]) * M_LAT,
                    (a.longitude.to_numpy()[:, None] - b.longitude.to_numpy()[None, :]) * M_LON)


def same(a, b, tolerance=SAME, shift=0.0, degrees=None):
    """Which events of two lists are the same: pairs of rows (of `a`, of `b`), one to one, closest in time first. With
    `degrees`, latitude and longitude may each differ by less than that."""
    off = np.abs(seconds(a.time, b.time) + shift)
    if degrees is not None:
        for c in ("latitude", "longitude"):
            off = np.where(np.abs(a[c].to_numpy()[:, None] - b[c].to_numpy()[None, :]) < degrees, off, np.inf)
    rows, columns = np.nonzero(off <= tolerance)
    pairs, left, right = [], set(), set()
    for k in np.argsort(off[rows, columns], kind="stable"):
        i, j = int(rows[k]), int(columns[k])
        if i not in left and j not in right:
            pairs.append((i, j))
            left.add(i)
            right.add(j)
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def by_chance(a, b):
    """The number of pairs when one list is moved in time: the mean over case.SHIFTS."""
    return float(np.mean([len(same(a, b, shift=s)) for s in SHIFTS]))


def write(table, name, digits=None):
    OUT.mkdir(exist_ok=True)
    (table if digits is None else table.round(digits)).to_csv(OUT / f"{name}.csv", index=False)
    print(f"-- {name}\n{table.to_string()}", flush=True)
