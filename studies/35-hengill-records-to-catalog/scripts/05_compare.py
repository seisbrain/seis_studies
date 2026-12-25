# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The operator's events against those of each way: which are found, at which step the others are lost, and how far
off the found ones are.

Writes results/{days,ways,min_picks_after,losses,by_magnitude,published,places,relocated,by_picks}.csv and data/measured/found.pkl."""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
from case import (  # noqa: E402
    BEST, BOTTOM, CHAINS, DAYS, DRAWS, FAR, M_LAT, M_LON, MEASURED, MIN_PICKS, OUT, SAME_PAPER, SAME_PICK, WAYS, span)

least = pd.read_csv(OUT / "min_picks.csv").set_index("way").min_picks
least["operator's picks"], least["operator's picks, defaults"] = least[BEST], MIN_PICKS
MAGNITUDES = [-np.inf, 0.0, 0.5, 1.0, 1.5, np.inf]
NAMES = ["below 0", "0 to 0.5", "0.5 to 1", "1 to 1.5", "1.5 and more"]


def located(way):
    return pickle.loads((MEASURED / "located" / f"{way}.pkl").read_bytes())


def count(mask):
    return int(np.sum(mask))


def operator(day):
    """The operator's events: origins with their magnitude."""
    events = r.operator(day)
    size = events.magnitudes.drop_duplicates("event_id").set_index("event_id").magnitude
    return r.origins(events).assign(magnitude=lambda o: o.event_id.map(size)), events.picks


def found_picks(picks, ours):
    """For each of the operator's picks, whether a pick of ours of that station and phase is within SAME_PICK."""
    out = np.zeros(len(picks), bool)
    where = ours.groupby([ours.station, ours.phase_hint.str[0]]).time
    groups = {key: np.sort(t.to_numpy()) for key, t in where}
    for k, p in enumerate(picks.itertuples()):
        times = groups.get((p.station, p.phase_hint[0]))
        if times is not None:
            i = np.searchsorted(times, np.datetime64(p.time))
            near = times[max(i - 1, 0): i + 1]
            out[k] = (np.abs(near - np.datetime64(p.time)) <= np.timedelta64(int(SAME_PICK * 1e9), "ns")).any()
    return out


def distances(a, b):
    """Epicentres apart, and depth of `a` below `b` (m), row by row."""
    a, b = (x.reset_index(drop=True) for x in (a, b))
    return np.hypot((a.latitude - b.latitude) * M_LAT, (a.longitude - b.longitude) * M_LON), a.depth - b.depth


STEPS = ["too few of the operator's own", "too few of them found", "association", "misplaced", "not relocated", "left"]
days, ways, losses, sizes, places, relocated, by_picks, kept = [], [], [], [], [], [], [], {}
for day in DAYS:
    theirs, every = operator(day)
    have = {f.split(".")[1] for f in r.files(day)}
    picks = every[every.station.isin(have)].reset_index(drop=True)
    second = located("operator's events")[day]
    yardstick = r.origins(second["located"]).set_index("event_id").loc[theirs.event_id].reset_index()
    bins = pd.cut(theirs.magnitude, MAGNITUDES, right=False, labels=NAMES)
    middle = r.apart(theirs, theirs[["latitude", "longitude"]].median().to_frame().T)[:, 0]
    days.append({"day": day, "stations_with_records": len(have), "events_of_the_operator": len(theirs),
                 "within_1_km_of_the_median_epicentre": count(middle <= 1000),
                 "their_median_depth_km": theirs.depth[middle <= 1000].median() / 1000,
                 "least_time_between_events_s": theirs.time.diff().dt.total_seconds().min(),
                 "picks_of_the_operator": len(every), "of_these_by_hand": count(every.evaluation_mode == "manual")})

    for way in [*WAYS, "operator's picks, defaults", "operator's picks"]:
        out = located(way)[day]
        ours = r.origins(out["located"])
        pairs = r.same(ours, theirs)
        far, deeper = distances(ours.iloc[pairs[:, 0]], theirs.iloc[pairs[:, 1]])
        _, deeper_second = distances(ours.iloc[pairs[:, 0]], yardstick.iloc[pairs[:, 1]])
        mine = picks.assign(event_id="") if way not in WAYS else r.picks(day, WAYS[way][0])
        hit = found_picks(picks, mine)
        is_s = picks.phase_hint.str.startswith("S")
        ways.append({"day": day, "way": way, "min_picks": int(least[way]), "events": len(ours), "of_the_operator": len(pairs),
                     "by_chance": r.by_chance(ours, theirs), "extra": len(ours) - len(pairs),
                     "at_octos_bottom": count(r.origins(out["associated"]).depth >= BOTTOM),
                     "p_found_percent": 100 * hit[~is_s].mean(), "s_found_percent": 100 * hit[is_s].mean(),
                     "epicentre_km": far.median() / 1000, "within_1_km_percent": 100 * (far <= 1000).mean(),
                     "deeper_km": deeper.median() / 1000, "deeper_than_second_km": deeper_second.median() / 1000})

        n = int(least[way])
        own = picks.groupby("event_id").size().reindex(theirs.event_id, fill_value=0).to_numpy()
        got = pd.Series(hit).groupby(picks.event_id).sum().reindex(theirs.event_id, fill_value=0).to_numpy()
        step = np.select([own < n, got < n], STEPS[:2], default=STEPS[2]).astype(object)
        step[pairs[far.to_numpy() > FAR, 1]] = "misplaced"
        good = pairs[far.to_numpy() <= FAR]
        step[good[:, 1]] = "left"
        if "relocated" in out:
            new = r.origins(out["relocated"]).set_index("event_id").method_id.str.endswith("growclust")
            moved = new.loc[ours.event_id.iloc[good[:, 0]]].to_numpy()
            step[good[~moved, 1]] = "not relocated"
        if way in CHAINS or way.startswith("operator"):
            losses.append({"day": day, "way": way, "min_picks": n, **{s: count(step == s) for s in STEPS}})
        for name in NAMES:
            inside = (bins == name).to_numpy()
            there = np.zeros(len(theirs), bool)
            there[pairs[:, 1]] = True
            sizes.append({"day": day, "way": way, "magnitude": name, "events": count(inside), "found": count(inside & there)})
        if way == BEST:
            kept[day] = {"ours": ours, "theirs": theirs, "pairs": pairs, "yardstick": yardstick}
            for low, high in ((0, 6), (6, 8), (8, 10), (10, 15), (15, 100)):
                inside = (got >= low) & (got < high)
                by_picks.append({"day": day, "found_picks_from": low, "below": high, "events": count(inside),
                                 "found": count(inside & np.isin(step, STEPS[3:]))})

    # places: hypocentres of three kinds against the operator's
    best = located(BEST)[day]
    for name, tables in (("this study, Hypoinverse", best["located"]), ("this study, NonLinLoc", best["nonlinloc"]),
                         ("operator's picks, Hypoinverse", second["located"]),
                         ("operator's picks, NonLinLoc", second["nonlinloc"]), ("published automatic", "SED_auto_LQ_ALL")):
        o = r.published(day, tables) if isinstance(tables, str) else r.origins(tables)
        pairs = r.same(o, theirs)
        far, deeper = distances(o.iloc[pairs[:, 0]], theirs.iloc[pairs[:, 1]])
        fit = o.standard_error.median() if "standard_error" in o else np.nan
        places.append({"day": day, "events_of": name, "events": len(pairs), "epicentre_km": far.median() / 1000,
                       "within_1_km_percent": 100 * (far <= 1000).mean(), "deeper_km": deeper.median() / 1000,
                       "rms_s": fit})

    # relocated: against the published relocated catalog, over the events that all have
    other = r.published(day, "SED_auto_HQ_MEDD")
    for way in CHAINS:
        out = located(way)[day]
        lists = {k: r.origins(out[k]) for k in ("located", "relocated", "hypodd")}
        done = {k: set(o.event_id[o.method_id.str.endswith({"relocated": "growclust", "hypodd": "hypodd"}[k])])
                for k, o in lists.items() if k != "located"}
        base = lists["located"]
        pairs = r.same(base, other)
        both = [(base.event_id[i], j) for i, j in pairs if all(base.event_id[i] in d for d in done.values())]
        row = {"day": day, "way": way, "correlations": out["cc"], "events": len(base), "growclust": len(done["relocated"]),
               "hypodd": len(done["hypodd"]), "published": len(other), "common": len(both)}
        for k, o in lists.items():
            if len(both) < 5:
                break
            a, b = o.set_index("event_id").loc[[i for i, _ in both]], other.iloc[[j for _, j in both]]
            d = np.column_stack([(a.longitude.to_numpy() - b.longitude.to_numpy()) * M_LON,
                                 (a.latitude.to_numpy() - b.latitude.to_numpy()) * M_LAT, a.depth.to_numpy() - b.depth.to_numpy()]) / 1000
            shift = np.median(d, axis=0)
            rest = d - shift
            row |= {f"{k}_shift_km": np.hypot(*shift[:2]), f"{k}_deeper_km": shift[2],
                    f"{k}_epicentre_km": np.median(np.hypot(rest[:, 0], rest[:, 1])), f"{k}_depth_km": np.median(np.abs(rest[:, 2]))}
        relocated.append(row)

# The published automatic catalogs, by the same rules and by the paper's
published = []
for day in DAYS:
    theirs, _ = operator(day)
    for name in ("SED_auto_LQ_ALL", "SED_auto_HQ_ALL", "SED_auto_HQ_MEDD"):
        o = r.published(day, name)
        pairs, wide = r.same(o, theirs), r.same(o, theirs, SAME_PAPER[0], degrees=SAME_PAPER[1])
        far, deeper = distances(o.iloc[pairs[:, 0]], theirs.iloc[pairs[:, 1]])
        published.append({"day": day, "catalog": name, "events": len(o), "of_the_operator": len(pairs), "by_the_paper's_rule": len(wide),
                          "by_chance": r.by_chance(o, theirs), "epicentre_km": far.median() / 1000,
                          "within_1_km_percent": 100 * (far <= 1000).mean(), "misplaced": count(far > FAR),
                          "deeper_km": deeper.median() / 1000})
        if name == "SED_auto_LQ_ALL":
            bins = pd.cut(theirs.magnitude, MAGNITUDES, right=False, labels=NAMES)
            there = np.isin(np.arange(len(theirs)), pairs[:, 1])
            sizes += [{"day": day, "way": "published automatic", "magnitude": m, "events": count(bins == m),
                       "found": count((bins == m) & there)} for m in NAMES]

# Looked at after the run, for the page: what other numbers of picks would have given, and the check as Octo's guide has
# it, each station's picks moved by any time of the day
after = []
warnings.simplefilter("ignore")  # of single events at the bottom, counted in 03_associate.py
for way in CHAINS[:2]:
    for n in (6, 7, 8, 9, 10, 11, 12):
        for day in DAYS:
            theirs, picks = operator(day)[0], r.picks(day, way)
            o = r.origins(octo.associate(picks, r.stations(), r.MODEL, min_picks=n).catalog)
            begin, end = span(day)
            long, codes, draws = (end - begin).total_seconds(), sorted(picks.station.unique()), []
            for draw in range(DRAWS):
                by = picks.station.map(pd.Series(np.random.default_rng(draw).uniform(0, long, len(codes)), codes))
                at = begin + pd.to_timedelta(((picks.time - begin).dt.total_seconds() + by) % long, unit="s")
                draws.append(len(octo.associate(picks.assign(time=at), r.stations(), r.MODEL, min_picks=n).catalog.events))
            after.append({"day": day, "way": way, "min_picks": n, "events": len(o), "of_the_operator": len(r.same(o, theirs)),
                          "from_shifted_picks": np.mean(draws)})

r.write(pd.DataFrame(days), "days", 1)
r.write(pd.DataFrame(ways), "ways", 2)
r.write(pd.DataFrame(after), "min_picks_after", 2)
r.write(pd.DataFrame(losses), "losses")
sizes = pd.DataFrame(sizes)
r.write(sizes[sizes.way.isin([*CHAINS, "operator's picks", "published automatic"])], "by_magnitude")
r.write(pd.DataFrame(published), "published", 2)
r.write(pd.DataFrame(places), "places", 3)
r.write(pd.DataFrame(relocated), "relocated", 3)
r.write(pd.DataFrame(by_picks), "by_picks")
(MEASURED / "found.pkl").write_bytes(pickle.dumps(kept))
