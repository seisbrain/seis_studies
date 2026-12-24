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
from case import CLASSIC, DAYS, MEASURED, NETWORKS, span  # noqa: E402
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
            for column in ("time", "start_time", "end_time"):
                found[column] = zero + (found[column] - zero) / 2
            yield f"{name}, half speed", found


def classic(waveforms):
    """FilterPicker, and AR-AIC on windows around its picks, as in the guide of seis.pick; changed, AR-AIC gets
    another band, and its picks are refined or not."""
    # a record broken off for a moment leaves pieces of a second or less, which cannot be tapered
    vertical = seis.Spool([p for p in waveforms.select(channel="*Z") if (c := p.get_coord("time")).max() - c.min() > np.timedelta64(10, "s")])
    if not len(vertical):
        return
    band = vertical.detrend("time").taper(time=(1.0, "s")).pass_filter(time=(2.0, 20.0), zerophase=False)
    found = pick.filterpicker(band)
    yield "FilterPicker", found
    before, after = pd.Timedelta("10s"), pd.Timedelta("30s")
    windows = seis.Spool([w for p in found.itertuples() for w in waveforms.select(time=(p.time - before, p.time + after))])
    for name, (options, refined) in CLASSIC.items():
        if len(found):
            both = pick.ar_aic(windows, **options).drop_duplicates(["network", "station", "phase_hint", "time"])
            yield name, pick.refine(waveforms, both) if refined else both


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
