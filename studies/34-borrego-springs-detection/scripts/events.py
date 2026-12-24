# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The events of each way and each list, and which of two lists are the same."""

import functools
import pickle

import numpy as np
import pandas as pd

from case import APART, BEFORE, DETECT, END, MEASURED, SAME, SEEN, SHIFTS, START, WAYS, known, seconds
from seis import detect

LEAST = 3  # stations of an event, at the least that is looked at
KNOWN = 1.0  # s: a detection this close to a known event is that one (max_time_difference of seis.detect)
MERGE = 2.0  # s: the authors keep one of the detections closer than this


@functools.lru_cache(2)
def load(name):
    return pickle.loads((MEASURED / "detections" / f"{name}.pkl").read_bytes())


@functools.cache
def network_ids():
    return frozenset(known().events.event_id)


def judged(table):
    """The events, sorted by time, without the hour that was seen before the rules were written."""
    inside = (table.time >= BEFORE) & (table.time < END) & ~((table.time >= SEEN[0]) & (table.time < SEEN[1]))
    return table[inside].sort_values("time", ignore_index=True)


def network():
    """The network's events with their magnitudes and the number of detection stations with a P pick."""
    t = known()
    out = t.origins.query("preferred")[["event_id", "time"]].copy()
    size = t.magnitudes.drop_duplicates("event_id").set_index("event_id").mag
    codes = [s.split(".")[1] for s in DETECT]
    picks = t.picks[(t.picks.phase_hint == "P") & t.picks.station.isin(codes)].groupby("event_id").station.nunique()
    return judged(out.assign(magnitude=out.event_id.map(size), picked=out.event_id.map(picks).fillna(0).astype(int)))


def published(threshold):
    t = pd.read_csv(MEASURED / "published.csv", parse_dates=["time"])
    return judged(t[(t["list"] == threshold) & (t.time >= START)])


def runs(way, half=None):
    """The events of a way, before the choice of a level, as lists of tables: those found, those that chance makes
    of the detections (one table for each of APART), those in the records reversed in time and, of seis, those of
    the quiet day. Or, with `half` (its number and its events), those found with this half of the known events."""
    file, together = WAYS[way]
    kept = load(file)
    if together is None:
        p, r = kept["days"], kept["reversed"]
        if half:
            return {"found": [p[(p.moved == 0) & p.template.isin(half[1])]]}
        return {"found": [p[p.moved == 0]], "moved": [p[p.moved == i + 1] for i in range(len(APART))], "reversed": [r]}
    if half:
        part = f"half {half[0]}"
        return {"found": [of_seis(kept[part], "days", together)]} if part in kept else None
    k = kept["all"]
    return {"found": [of_seis(k, "days", together)], "moved": [of_seis(k, "days", together, a) for a in APART],
            "reversed": [of_seis(k, "reversed", together)], "before": [of_seis(k, "before", together)]}


def at_level(table, level, known_times):
    """The new events at a level, sorted: those of so many stations, or the peaks of so many deviations merged.
    Those within KNOWN of the events that made the templates are these, and left out."""
    t = table[table.stations >= level] if "stations" in table else merged(table[table.ratio >= level])
    return judged(t[~close(t.time, known_times, KNOWN)])


def of_seis(kept, run, together, apart=0.0):
    """The new events of the detections, joined where LEAST stations agree within `together` seconds. `apart`
    moves the detections of each station by a time of its own (s)."""
    detectors, found = kept["detectors"], kept[run]
    if apart:
        own = found.station.map({s: i for i, s in enumerate(dict.fromkeys(detectors.table.station))}) * apart
        length = (END - START).total_seconds()  # what leaves at the end comes in at the beginning
        found = found.assign(time=START + pd.to_timedelta((seconds(found.time) + own.to_numpy()) % length, "s"))
        found = found.sort_values("time", ignore_index=True)
    events = detect.associate(found, detectors, min_stations=LEAST, max_time_difference=together)
    new = events.origins[events.origins.preferred & ~events.origins.event_id.isin(network_ids())]
    return new.assign(stations=new.associated_station_count)[["time", "stations"]]


def merged(peaks):
    """The events of the authors' way: the largest of the peaks less than MERGE apart."""
    p = peaks.sort_values("mean", ascending=False)
    at, keep, cells = seconds(p.time), [], {}
    for i in np.sort(np.unique(np.floor(at / 0.1), return_index=True)[1]):  # the largest of each tenth of a second
        cell = int(at[i] // MERGE)
        if all(abs(at[i] - t) >= MERGE for c in (cell - 1, cell, cell + 1) for t in cells.get(c, ())):
            cells.setdefault(cell, []).append(at[i])
            keep.append(i)
    return p.iloc[keep][["time", "template", "ratio"]]


def close(times, others, within):
    """Which of `times` have one of `others` within so many seconds."""
    a, b = seconds(times), np.sort(seconds(others))
    if not len(b):
        return np.zeros(len(a), bool)
    i = np.clip(np.searchsorted(b, a), 1, max(len(b) - 1, 1))
    return np.minimum(np.abs(b[np.minimum(i, len(b) - 1)] - a), np.abs(b[i - 1] - a)) <= within


def pairs(a, b, within=SAME):
    """The events of two lists of times (s) that are the same: one to one, the closest first."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    order = np.argsort(b)
    low, high = np.searchsorted(b[order], a - within), np.searchsorted(b[order], a + within, side="right")
    i = np.repeat(np.arange(len(a)), high - low)
    j = order[np.concatenate([np.arange(x, y) for x, y in zip(low, high, strict=True)] or [[]]).astype(int)]
    one, two, out = np.zeros(len(a), bool), np.zeros(len(b), bool), []
    for k in np.argsort(np.abs(a[i] - b[j]), kind="stable"):
        if not one[i[k]] and not two[j[k]]:
            one[i[k]] = two[j[k]] = True
            out.append((i[k], j[k]))
    return np.array(out, int).reshape(-1, 2)


def by_chance(a, b, within=SAME):
    """For each event of `b`, how often it has a partner when `a` is moved: the share that chance alone gives."""
    hit = np.zeros(len(b))
    for shift in SHIFTS:
        hit[pairs(np.asarray(a) + shift, b, within)[:, 1]] += 1
    return hit / len(SHIFTS)
