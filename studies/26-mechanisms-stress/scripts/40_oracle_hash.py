# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of HASH's mechanisms: HASH v1.2 (hash_seis, built by seis's scripts/build_reference.sh)
on the 150 events of the first draw, for both networks, from polarities and with S/P ratios too.

The programs draw other random numbers, so `REALIZATIONS` runs of each are compared, event by event,
with the statistics and the limits of seis's own Monte-Carlo test (crates/seis-hash/tests/diff_mc.rs),
as study 15 does: the two programs may differ no more than the original does from itself. seis is
compared as the study ran it, and as seis.source.hash.legacy, which has the errors of HASH v1.2
that seis corrects (deviations 1 to 3 and 27 of its PORTING.md).

HASH has no seed, and its random streams restart with every run. So its realizations are one run on
copies of the events, through which the streams run on. The depths of an event take
12 (n_trials - 1) numbers of a stream that repeats after 120,050; no two copies of an event share any.

Writes results/oracle_hash.csv (against the truth), oracle_hash_events.csv (one realization of each,
event by event), oracle_hash_limits.csv and the part `hash` of oracle_tolerances.json.
"""

import functools
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import seis.source.hash as hash  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402
from oracles import DRAW, RESULTS, study_mechanisms, tolerances, write  # noqa: E402
from seis.test.reference.hash import focal_mechanisms as original_hash  # noqa: E402

KEYS = ["strike", "dip", "rake"]
REALIZATIONS = 8
TRIALS = 30  # seis's default and the original's
PERIOD, TAKEN = 120_050, 12 * (TRIALS - 1)


def original(*args, **options):
    """HASH v1.2, called as seis's `focal_mechanisms` is."""
    return SimpleNamespace(catalog=original_hash(*args, timeout=3600, **options))


SIDES = {"as run": hash.focal_mechanisms, "legacy mode": hash.legacy.focal_mechanisms}
events, located = truth.events(DRAW), truth.located(DRAW, truth.events(DRAW))
picks = truth.measured(DRAW, truth.arrivals(events))
study = study_mechanisms()
for k in range(1, REALIZATIONS):  # how far apart in the stream the copies of an event are
    gap = k * len(events) * TAKEN % PERIOD
    assert min(gap, PERIOD - gap) >= TAKEN, k


def solutions(seen, use, program):
    """The preferred mechanisms with their probability and both stated plane uncertainties."""
    raw = []

    def keep(*args, **options):
        raw.append(program(*args, **options))
        return raw[-1]

    place = located if "-" not in seen.event.iloc[0] else pd.concat([located.assign(event=located.event + f"-{k}") for k in range(REALIZATIONS)], ignore_index=True)
    out = user.mechanisms(place, seen, use_ratios=use, program=keep)
    m = raw[0].catalog.focal_mechanisms.set_index("event_id")
    m = m[m.preferred.astype(bool)].loc[out.event]
    other = [float(re.search(r"auxiliary plane uncertainty (\d+) deg", " ".join(c))[1]) for c in m.comments]
    return out.assign(probability=m.probability.to_numpy(float), stated=(out.plane_uncertainty + other) / 2)


def originals(seen, use):
    """The realizations of the original: one run on copies of the events, one copy after the other."""
    copies = pd.concat([seen.assign(event=seen.event + f"-{k}") for k in range(REALIZATIONS)], ignore_index=True)
    out = solutions(copies, use, functools.partial(original, n_trials=TRIALS))
    name = out.event.str.split("-", expand=True)
    return [out[name[1] == str(k)].assign(event=name[0]).reset_index(drop=True) for k in range(REALIZATIONS)]


def turns(a, b):
    """The angles between two tables of mechanisms, on the events of both."""
    both = a.merge(b, on="event", suffixes=("_a", "_b"))
    return pd.Series(angles.kagan(both[[f"{k}_a" for k in KEYS]].T.to_numpy(), both[[f"{k}_b" for k in KEYS]].T.to_numpy()), both.event)


def middle(v):
    """diff_mc.rs's median: the upper of the two middle values."""
    return float(np.sort(v)[len(v) // 2])


def apart(a, b):
    both, turn = a.merge(b, on="event", suffixes=("_a", "_b")), turns(a, b)
    return {"median rotation": middle(turn), "mean rotation": turn.mean(), "probability": (both.probability_a - both.probability_b).abs().mean(),
            "stated uncertainty": (both.stated_a - both.stated_b).abs().mean(), "other grade": (both.quality_a != both.quality_b).sum(),
            "found by one only": len(set(a.event) ^ set(b.event))}


def average(pairs):
    return pd.DataFrame([apart(a, b) for a, b in pairs]).mean()


def bias(ours, theirs, name):
    """The mean difference of `name` over the events that all realizations solve, and 3 standard errors of it."""
    a, b = (pd.concat([t.set_index("event")[name] for t in side], axis=1, join="inner") for side in (ours, theirs))
    a, b = a.align(b, join="inner", axis=0)
    spread = [np.std(np.concatenate([(t.iloc[:, k] - t.iloc[:, 0]).to_numpy() for k in range(1, REALIZATIONS)]), ddof=1) for t in (a, b)]
    return (a.mean(axis=1) - b.mean(axis=1)).mean(), 3 * np.sqrt((spread[0] ** 2 + spread[1] ** 2) / (2 * REALIZATIONS) / len(a)), len(a)


rows, each, limits = [], [], []
for stations in case.NETWORKS:
    seen = picks[picks.station.isin(case.STATIONS.station[:stations])]
    for way, use in (("polarities", False), ("ratios", True)):
        label = dict(stations=stations, way=way)
        theirs = originals(seen, use)
        plain = solutions(seen, use, original)
        pd.testing.assert_frame_equal(plain, theirs[0])  # the first copy is an ordinary run
        mine = study[(study.stations == stations) & (study.way == way)].reset_index(drop=True)
        ours = {side: [solutions(seen, use, functools.partial(program, seed=s, n_trials=TRIALS)) for s in range(REALIZATIONS)] for side, program in SIDES.items()}
        as_study = user.mechanisms(located, seen, use_ratios=use)
        pd.testing.assert_frame_equal(as_study, mine[as_study.columns], check_dtype=False)  # the study's results
        pd.testing.assert_frame_equal(as_study, ours["as run"][0][as_study.columns])
        for name, runs in (("seis, as run", ours["as run"]), ("seis, legacy mode", ours["legacy mode"]), ("HASH v1.2", theirs)):
            one = pd.DataFrame([dict(found=len(t), a_or_b=t.quality.isin(["A", "B"]).sum(), median=turns(t, events).median(), worst_tenth=turns(t, events).quantile(0.9)) for t in runs])
            rows.append(label | dict(program=name) | {f"{c}_{what}": v for c in one for what, v in (("first", one[c][0]), ("low", one[c].min()), ("high", one[c].max()))})
        both = as_study.merge(theirs[0], on="event", how="outer", suffixes=("_seis", "_hash"))
        each.append(both.assign(**label, apart=both.event.map(turns(as_study, theirs[0]))))
        noise = average([(theirs[0], t) for t in theirs[1:]])
        allowed = {"median rotation": 1.25 * noise["median rotation"] + 1, "mean rotation": 1.25 * noise["mean rotation"] + 1,
                   "probability": 1.25 * noise["probability"] + 0.01, "stated uncertainty": 1.25 * noise["stated uncertainty"] + 0.5,
                   "other grade": noise["other grade"] + 2, "found by one only": noise["found by one only"] + 1}
        for side, runs in ours.items():
            between = average(zip(runs, theirs))
            for k, most in allowed.items():
                limits.append(label | dict(seis=side, what=k, original_from_itself=noise[k], allowed=most, seen=between[k], within=between[k] <= most))
            for k in ("probability", "stated uncertainty"):
                off, most, n = bias(runs, theirs, "stated" if k == "stated uncertainty" else k)
                assert n >= 10
                limits.append(label | dict(seis=side, what=f"{k}, bias", allowed=most, seen=off, within=abs(off) <= most))
        print(label, "done", flush=True)
write(pd.DataFrame(rows), "oracle_hash")
pd.concat(each).to_csv(RESULTS / "oracle_hash_events.csv", index=False, float_format="%.6g")
limits = pd.DataFrame(limits)
write(limits, "oracle_hash_limits")
tolerances({f"hash, {side}": dict(allowed="the limits of oracle_hash_limits.csv", why="those of seis's Monte-Carlo test diff_mc.rs", realizations=REALIZATIONS, limits=len(g), met=int(g.within.sum()), within=bool(g.within.all()))
            for side, g in limits.groupby("seis", sort=False)})
