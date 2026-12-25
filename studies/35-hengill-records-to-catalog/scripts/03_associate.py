# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""From picks to events, for each way of case.WAYS. The operator's list is not read here: `min_picks` is chosen by
the picks alone, by how many events come out when each station's picks are moved by a time of its own.

Writes data/measured/events/<way>.pkl and results/{chance,min_picks}.csv."""

import pickle
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
from case import CHANCE, DAYS, DRAWS, MEASURED, MIN_PICKS, MOVED, TRIED, WAYS  # noqa: E402

places = records.stations()


def moved(picks, draw):
    """Each station's picks moved by a random time of up to MOVED."""
    codes = picks.network + "." + picks.station
    names = sorted(codes.unique())
    by = pd.Series(np.random.default_rng(draw).uniform(-MOVED, MOVED, len(names)), names)
    return picks.assign(time=picks.time + pd.to_timedelta(codes.map(by), unit="s"))


def events(picks, **options):
    return octo.associate(picks, places, records.MODEL, **options).catalog


def smallest(picker, options):
    """The smallest number of picks an event with at most one chance event in 1 / CHANCE found, over both days; the largest tried if none has."""
    rows = []
    for n in TRIED[::-1]:
        chance = found = 0
        for day in DAYS:
            picks = records.picks(day, picker)
            found += len(events(picks, **options, min_picks=n).events)
            with ThreadPoolExecutor(8) as pool:
                draws = pool.map(lambda k, p=picks: len(events(moved(p, k), **options, min_picks=n).events), range(DRAWS))
                chance += sum(draws) / DRAWS
        rows.append({"picker": picker, "min_picks": n, "found": found, "from_moved_picks": chance})
        if chance > CHANCE * found:
            break
    allowed = [r["min_picks"] for r in rows if r["from_moved_picks"] <= CHANCE * r["found"]]
    return rows, min(allowed, default=TRIED[-1])


chance, chosen, said = [], [], []
(MEASURED / "events").mkdir(parents=True, exist_ok=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for way, (picker, options) in WAYS.items():
        options = dict(options)
        if options.get("min_picks") == "check":
            del options["min_picks"]
            rows, options["min_picks"] = smallest(picker, options)
            chance += rows
        out = {day: events(records.picks(day, picker), **options) for day in DAYS}
        (MEASURED / "events" / f"{way}.pkl").write_bytes(pickle.dumps(out))
        chosen.append({"way": way, "min_picks": options.get("min_picks", MIN_PICKS), "max_residual": options.get("max_residual", 1.5),
                       **{day: len(out[day].events) for day in DAYS}})
        print(chosen[-1], flush=True)
records.write(pd.DataFrame(chance), "chance", 2)
records.write(pd.DataFrame(chosen), "min_picks")
print(pd.Series([f"{type(w.message).__name__}: {str(w.message)[:200]}" for w in caught]).value_counts().to_string())
