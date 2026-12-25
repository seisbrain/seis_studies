# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The events that both sides have, and those of one side only, at stations that no detection used: four of the
temporary network YN, which neither the network's analysts nor the authors had, and the four kept out here.

Two measures, each beside what it gives when all events are moved by some seconds (SHIFTS):
- louder: whether the ground moves more at the times of P and S than before P. It knows nothing of likeness.
  Of each event the step in amplitude is averaged over the stations, and is compared with those of the moved
  events: 50 of 100 are larger by chance, all 100 for events that stand out of everything.
- alike: whether at least two stations have a detection of seis with an origin time within SAME of it, each
  known event being a template of its own. The network has no picks at YN, so there P is taken to come after
  the distance divided by 5 km/s, which only places the window.

Added after the first comparison: the same for the events that the choice of the level left out (LOOSER), to see
whether the count of false events behind that choice is too high.

results/check.csv: shares over groups of FEWEST events or more."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import seis  # noqa: E402
import events as e  # noqa: E402
from case import (  # noqa: E402
    ARRIVALS, BEFORE_P, DATA, END, FEWEST, KEPT_OUT, MAINSHOCK, OUT, P_WINDOW, PLACE, RATE, S_WINDOW, SAME, SHIFTS,
    START, TEMPORARY, TEMPORARY_FROM, WAYS, WINDOW, known, records, seconds)
from seis import detect  # noqa: E402

SETS = {"temporary": TEMPORARY, "kept out": KEPT_OUT}
#: Events that are not strict enough: from the first level to the second. 9.5 deviations is where the authors' way
#: would stand if false events were counted in the reversed records alone.
LOOSER = {"single 100 close": (3, 4), "authors": (9.5, 14)}


def with_straight_rays(tables, stations):
    """The known events with a P pick at each of `stations`, from the distance and 5 km/s."""
    places = seis.read_inventory(str(DATA / "network" / "stations_yn.xml")).stations
    o = tables.origins.query("preferred")
    rows = []
    for s in stations:
        code = s.split(".")[1]
        p = places[places.station == code].iloc[0]
        north = (o.latitude - p.latitude) * 111_200.0
        east = (o.longitude - p.longitude) * 111_200.0 * np.cos(np.radians(PLACE[0]))
        away = np.sqrt(north**2 + east**2 + (o.depth + p.elevation) ** 2)
        rows.append(pd.DataFrame({"pick_id": [f"{e}/{code}" for e in o.event_id], "event_id": o.event_id.to_numpy(), "network": s[:2], "station": code,
                                  "phase_hint": "P", "time": (o.time + pd.to_timedelta(away / 5000.0, "s")).to_numpy()}))
    return tables.replace(picks=pd.concat(rows, ignore_index=True))


def origins_at(name):
    """The origin times (s) that the detections at each station of a set give."""
    stations = SETS[name]
    tables, days = known(), records("days", stations)
    if name == "temporary":
        tables, noise = with_straight_rays(tables, stations), days.select(time=(None, MAINSHOCK - pd.Timedelta("30s")))
    else:
        noise = records("quiet", stations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detectors = detect.set_thresholds(detect.make_detectors(tables, days, **WINDOW), noise)
        found = detect.scan(days, detectors)
    origin = tables.origins.query("preferred").set_index("event_id").time
    p = tables.picks[tables.picks.phase_hint == "P"].drop_duplicates(["event_id", "station"])
    after = (p.time - p.event_id.map(origin)).dt.total_seconds().set_axis(pd.MultiIndex.from_frame(p[["event_id", "station"]]))
    at = seconds(found.time) - after.reindex(pd.MultiIndex.from_frame(found[["event_id", "station"]])).to_numpy()
    print(name, detectors.table.groupby("station").agg(detectors=("n_events", "size"), threshold=("threshold", "median")).to_dict(),
          found.groupby("station").size().to_dict(), flush=True)
    return {s: np.sort(at[found.station == s]) for s in found.station.unique()}


def stations_that_see(times, at):
    """At how many of the stations each event is seen."""
    t = np.asarray(times, float)
    out = np.zeros(len(t), int)
    for a in at.values():
        i = np.clip(np.searchsorted(a, t), 1, len(a) - 1)
        out += np.minimum(np.abs(a[i] - t), np.abs(a[i - 1] - t)) <= SAME
    return out


class Motion:
    """The motion of the ground at a set of stations: summed squares, for the mean square of any window."""

    def __init__(self, name):
        self.of = {}
        n = int((END - START).total_seconds() * RATE)
        for s in SETS[name]:
            code, square = s.split(".")[1], {"Z": np.zeros(n), "H": np.zeros(n)}
            for p in records("days", [s]):
                first = round(seconds([p.get_coord("time").min()])[0] * RATE)
                data = np.asarray(p.data)[0][max(-first, 0):n - first].astype(float)
                at = max(first, 0)
                square["Z" if str(p.get_array("channel")[0]).endswith("Z") else "H"][at:at + len(data)] += data**2
            self.of[code] = {k: np.concatenate([[0.0], np.cumsum(v)]) for k, v in square.items()}

    def step(self, times):
        """log10 of the amplitude at P (vertical) and S (horizontal) over that before P, the mean of both and of
        the stations; without the stations that have no records then."""
        times, out = np.asarray(times, float), []
        for code, r in self.of.items():
            p, s = ARRIVALS[code]
            n = len(r["Z"]) - 1

            def mean(c, middle, window, n=n):
                a, b = (np.clip(np.round((times + middle + w) * RATE).astype(int), 0, n) for w in window)
                return (c[b] - c[a]) / np.maximum(b - a, 1)

            with np.errstate(all="ignore"):
                one = np.log10(mean(r["Z"], p, P_WINDOW) / mean(r["Z"], p, BEFORE_P)) / 2
                two = np.log10(mean(r["H"], s, S_WINDOW) / mean(r["H"], p, BEFORE_P)) / 2
            step = (one + two) / 2
            out.append(np.where(np.isfinite(step), step, np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(out, axis=0)


def measures(times, motion, at):
    """The two measures of a group of events, and what chance gives."""
    t = np.asarray(times, float)
    t = t[t > (TEMPORARY_FROM - START).total_seconds() + 60]
    if len(t) < FEWEST:
        return {"events": len(t)}
    step, moved = motion.step(t), np.sort(np.concatenate([motion.step(t + s) for s in SHIFTS]))
    moved = moved[np.isfinite(moved)]
    larger = (np.searchsorted(moved, step) + np.searchsorted(moved, step, side="right")) / 2 / len(moved)
    alike = lambda x: (stations_that_see(x, at) >= 2).mean()  # noqa: E731
    return {"events": len(t), "louder": round(float(np.nanmean(larger)), 3), "alike": round(float(alike(t)), 3),
            "alike_by_chance": round(float(np.mean([alike(t + s) for s in SHIFTS])), 3)}


if __name__ == "__main__":
    import json

    choice, rows, groups = json.loads((OUT / "choice.json").read_text()), [], {}
    net, theirs = e.network(), e.published(12.0)
    theirs = theirs[~theirs.network].reset_index(drop=True)
    for way in WAYS:
        r = e.runs(way)
        ours, *false = (e.at_level(t, choice[way]["12"], net.time) for t in r["found"] + r["moved"])
        both = e.pairs(seconds(ours.time), seconds(theirs.time))
        mine, their = np.zeros(len(ours), bool), np.zeros(len(theirs), bool)
        mine[both[:, 0]], their[both[:, 1]] = True, True
        groups |= {(way, "both"): seconds(ours.time[mine]), (way, "only ours"): seconds(ours.time[~mine]),
                   (way, "only theirs"): seconds(theirs.time[~their]), (way, "made by chance"): seconds(pd.concat(false).time)}
        if way in LOOSER:
            low, high = LOOSER[way]
            for group, tables in (("looser", r["found"]), ("looser, made by chance", r["moved"])):
                t = pd.concat(e.at_level(x, low, net.time) for x in tables)
                groups[way, f"{group}: {low:g} to {high:g}"] = seconds(t.time[t["stations" if "stations" in t else "ratio"] < high])
    groups |= {("published", "new"): seconds(theirs.time), ("published", "the network's"): seconds(net.time)}
    for name in SETS:
        motion, at = Motion(name), origins_at(name)
        for (way, group), times in groups.items():
            rows.append({"stations": name, "way": way, "group": group, **measures(times, motion, at)})
    out = pd.DataFrame(rows)
    out.loc[out.group == "the network's", ["alike", "alike_by_chance"]] = np.nan  # they are the templates
    out.to_csv(OUT / "check.csv", index=False)
    print(out.to_string())
