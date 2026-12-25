# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Measure two-sided coda changes and score drops in percentage points."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import seis
import seis.io as sio
from seis import core, dvv

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
start = perf_counter()
lags = dict(lag_min=2., lag_max=10., side="both")
band = dict(frequency_min=1., frequency_max=7., max_dvv=0.02)
windows = dict(window_length=2., settings=dict(window_step=0.5))
methods = {"stretching": (dvv.stretching, band), "wcc": (dvv.wcc, windows),
           "mwcs": (dvv.mwcs, band | windows)}
# The largest change WCC looks for: for each reference the largest that its RiskySettingWarning
# calls safe, as beyond it a window can take the correlation peak of another period.
WCC_MAX_DVV = dict(CLC=dict(EE=0.0116, EN=0.0132, EZ=0.0105, NN=0.0152, NZ=0.0149, ZZ=0.0115),
                   SRT=dict(EE=0.0231, EN=0.0190, EZ=0.0202, NN=0.0188, NZ=0.0186, ZZ=0.0217))
LAG = seis.get_coord(start=-20., step=0.05, shape=801)
rows = []


def patch(rows):
    """Correlations, one to a row, as a patch with a channel for each."""
    return seis.Patch(rows, coords={"channel": range(len(rows)), "lag_time": LAG},
                      dims=("channel", "lag_time"))


for station in ("CLC", "SRT"):
    with np.load(OUT / f"{station}.npz") as f:
        dates = f.files
        data = np.stack(list(f.values()), axis=1)
    for pair, stacks in zip(("EE", "EN", "EZ", "NN", "NZ", "ZZ"), data, strict=True):
        ref = patch(stacks.mean(axis=0, keepdims=True))
        current = patch(stacks)
        for method, (function, options) in methods.items():
            if method == "wcc":
                options = options | dict(max_dvv=WCC_MAX_DVV[station][pair])
            t = function(ref, current, **lags, **options)
            rows.append(t.assign(date=dates, station=station, pair=pair, method=method))
pairs = pd.concat(rows, ignore_index=True)
# Use the stretching coefficient for all three fits to hold the pair mix constant.
keys = ["date", "station", "pair"]
weights = pairs.query('method == "stretching"')[keys + ["cc"]].rename(columns={"cc": "weight_cc"})
pairs = pairs.merge(weights, on=keys, validate="m:1")
pairs.to_csv(OUT / "fits.csv", index=False)
valid = pairs.dropna(subset=["dvv", "weight_cc"])
daily = valid.groupby(["station", "method", "date"]).apply(
    lambda g: np.average(g.dvv*100, weights=g.weight_cc**2)).rename("percent").reset_index()
daily.to_csv(OUT / "daily.csv", index=False)
metrics = []
for (sta, method), g in daily.groupby(["station", "method"]):
    series = g.set_index("date").percent.sort_index()
    pre = series.loc[:"2019-07-03"]
    between = series["2019-07-05"]
    late = series.loc["2019-07-07":]
    # The SD with NumPy: pandas' std would use bottleneck where it is installed, which rounds differently.
    metrics.append(dict(station=sta, method=method, pre=pre.mean(), sigma=np.std(pre.to_numpy(), ddof=1),
                        between=between, change=between-pre.mean(), minimum=late.min(),
                        date=late.idxmin(), drop=late.min()-between, last=late.index[-1],
                        end=late.iloc[-1], remaining=late.iloc[-1]-pre.mean(),
                        rebound=late.iloc[-1]-late.min()))
table = pd.DataFrame(metrics)
table.to_csv(OUT / "metrics.csv", index=False)
scores = []


def score(name, limit, value, passed, reason):
    scores.append(dict(criterion=name, limit=limit, observed=value,
                       verdict="met" if passed else "missed", reason=reason))


a = table.query('method == "stretching"').set_index("station")
b = table.query('method == "wcc"').set_index("station")
for sta, r in a.iterrows():
    score(sta+" drop", "−2.6 to −0.2 pp", r["drop"], -2.6 <= r["drop"] <= -0.2, "Minimum after July 6 minus July 5")
    z = -r["drop"]/r.sigma
    score(sta+" detection", ">3 SD", z, z > 3, "Pre-July 4 sample SD")
for sta, r in a.iterrows():
    ratio = abs(r.change/r["drop"])
    score(sta+" intershock departure", "<0.5 drop", ratio, ratio < .5, "Absolute July 5 departure from pre-event mean divided by drop size")
for sta, r in a.iterrows():
    w = b.loc[sta, "drop"]
    score(sta+" WCC sign", "same", w, w*r["drop"] > 0, "WCC drop in percentage points")
    delta = abs(w-r["drop"])
    score(sta+" WCC difference", "≤0.2 pp", delta, delta <= .2, "Each method uses its own minimum")
r = a.loc["SRT"]
z = -r.remaining/r.sigma  # SDs below the pre-event mean
score("SRT recovery", ">1 SD below baseline", z, z > 1, r["last"])
(OUT / "acceptance.json").write_text(json.dumps(scores, indent=2))
shocks = sio.read_events(STUDY / "data/ridgecrest-dvv/mainshocks.xml")
events = sorted((str(e.preferred_origin().time), e.preferred_magnitude().mag) for e in core.to_catalog(shocks))
plot = dict(events=events, daily=daily.to_dict("records"))
(STUDY / "fig/dvv.json").write_text(json.dumps(plot))
(OUT / "measurement.json").write_text(json.dumps(dict(**lags, **band, **windows, wcc_max_dvv=WCC_MAX_DVV,
    events=events, seconds=perf_counter()-start, fits=len(pairs), valid=len(valid)), indent=2))
