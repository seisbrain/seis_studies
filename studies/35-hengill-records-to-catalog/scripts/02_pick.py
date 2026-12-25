# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Pick the two days, station by station, with each of the pickers.

Writes data/measured/picks/<day>.parquet and results/{pickers,warnings_picks}.csv."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
import seis  # noqa: E402
from case import DAYS, GUIDE, MEASURED, NEAR, NETWORKS, RAW, RECIPES, SEARCH, span  # noqa: E402
from seis import pick  # noqa: E402


def slow(patch, zero):
    """The record as if its samples were twice as far apart, and its time twice as long after `zero`."""
    time = patch.get_coord("time")
    return seis.Patch.from_timeseries(patch.data, start=zero + 2 * (time.min() - zero), step=2 * time.step_exact,
                                      channel=patch.get_array("seed_id"))


def networks(waveforms, zero):
    for name, model in NETWORKS.items():
        yield name, (normal := pick.model_pick(waveforms, model))
        if all(p.get_coord("time").step > np.timedelta64(7, "ms") for p in waveforms):
            yield f"{name}, half speed", normal  # 100 samples a second or fewer: at half speed too few are left
        else:
            found = pick.model_pick(seis.Spool([slow(p, zero) for p in waveforms]), model)
            for column in ("time", "time_min", "time_max"):
                found[column] = zero + (found[column] - zero) / 2
            yield f"{name}, half speed", found


def classic(waveforms):
    """FilterPicker, AR-AIC on windows around its picks, and `refine`, with the records that RECIPES gives to each."""
    # a record broken off for a moment leaves pieces of a second or less, which cannot be tapered
    raw = seis.Spool([p for p in waveforms if (c := p.get_coord("time")).max() - c.min() > np.timedelta64(10, "s")])
    if not len(raw.select(channel="*Z")):
        return
    copies = {band: raw.detrend("time").taper(time=(1.0, "s")).pass_filter(time=band, zerophase=False).load()
              for band in {b for recipe in RECIPES.values() for b in recipe if b}}
    copies[RAW] = raw
    found = {band: pick.filterpicker(copies[band]) for band in (GUIDE, NEAR)}
    yield "FilterPicker", found[GUIDE]
    before, after = pd.Timedelta("10s"), pd.Timedelta("30s")
    for name, (first, second, last) in RECIPES.items():
        if len(found[first]):
            windows = seis.Spool([w for p in found[first].itertuples() for w in copies[second].select(time=(p.time - before, p.time + after))])
            both = pick.ar_aic(windows, **SEARCH[first])
            both = both if last is None else pick.refine(copies[last], both)
            yield name, both.drop_duplicates(["network", "station", "phase_hint", "time"])


said = []
for day in DAYS:
    out, zero = [], np.datetime64(day, "ns")
    for station in records.files(day):
        waveforms = records.read(day, station)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for way in (networks(waveforms, zero), classic(waveforms)):
                out += [found.drop(columns="comments").assign(picker=name) for name, found in way]
        said += [{"day": day, "kind": type(w.message).__name__, "says": str(w.message)[:200]} for w in caught]
        print(day, station, sum(map(len, out)), flush=True)
    table = pd.concat(out, ignore_index=True)
    begin, end = span(day)
    table = table[(table.time >= begin) & (table.time < end)].reset_index(drop=True)
    table["resource_id"] = [f"pick/{i}" for i in range(len(table))]
    (MEASURED / "picks").mkdir(parents=True, exist_ok=True)
    table.to_parquet(MEASURED / "picks" / f"{day}.parquet")

count = pd.concat([pd.read_parquet(MEASURED / "picks" / f"{d}.parquet").assign(day=d) for d in DAYS])
records.write(count.groupby(["day", "picker"]).agg(
    stations=("station", "nunique"), p=("phase_hint", lambda x: (x == "P").sum()), s=("phase_hint", lambda x: (x == "S").sum())
).reset_index(), "pickers")
said = pd.DataFrame(said, columns=["day", "kind", "says"])
records.write(said.groupby(["day", "kind"]).size().rename("times").reset_index(), "warnings_picks")
print(said.drop_duplicates("says").to_string())
