# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Can the inversion of 07_velocity.py give back a model that is known? The events and pairs of station and phase are
the study's; the times are made up in the published model, with the station corrections found for it and a scatter as
large as the misfit of the real picks. The made-up stations are at sea level, in the times and in the inversion.

Tried with seis's default of 20 more start models and with 100, and with 100 on the real picks as well. Needs
data/measured/velocity.pkl and results/velocity_runs.csv. Writes results/known_model.csv; `deeper_km` there is against
the depths with the published velocities held."""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
from case import M_LAT, M_LON, MEASURED, OUT, TRUSTED  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import traveltime  # noqa: E402

DRAWS, TRIALS = 3, (20, 100)  # draws of the scatter; start models tried

kept = pickle.loads((MEASURED / "velocity.pkl").read_bytes())
held, start = kept["published velocities held"], kept["seis"]["start"]
known, given = held["start"], held["given"]
layers = known.to_frame()
trusted = layers.depth_min.between(*TRUSTED)
rms = pd.read_csv(OUT / "velocity_runs.csv").set_index("run").loc["seis"]
places = r.stations()

# the events where they are located with the published velocities held
truth = r.origins(held["located"]).set_index("event_id")
truth["depth"] = truth.depth.clip(lower=50.0)
picks = given["picks"].merge(places[["network", "station"]], on=["network", "station"])
picks = picks[picks.event_id.isin(truth.index)].drop_duplicates(["event_id", "station", "phase_hint"]).reset_index(drop=True)
e, s, phase = truth.loc[picks.event_id], places.set_index("station").loc[picks.station], picks.phase_hint.str[0]
far = np.hypot((e.latitude.to_numpy() - s.latitude.to_numpy()) * M_LAT, (e.longitude.to_numpy() - s.longitude.to_numpy()) * M_LON)
seconds = np.array([traveltime.first_arrival(known, *of).travel_time for of in zip(e.depth, far, phase, strict=True)])
late = held["delays"].set_index("station").reindex(picks.station)
seconds += np.where(phase == "P", late.p_delay, late.s_delay)
scatter = np.where(phase == "P", rms.p_rms_s, rms.s_rms_s)

rows = []


def invert(times, draw, some, stations, trials):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        located, _, found, _, fit = locate.invert_velocity_model({"events": given["events"], "picks": some}, stations, start, n_trials=trials)
    off = 100 * np.abs(found[["vp", "vs"]] / layers[["vp", "vs"]] - 1)[trusted].to_numpy()
    depth, is_p = r.origins(located).set_index("event_id").depth, fit.phase == "P"
    rows.append({"times": times, "draw": draw, "start_models": trials, "off_percent": np.median(off), "largest_off_percent": off.max(),
                 "deeper_km": (depth - truth.depth.reindex(depth.index)).median() / 1000,
                 "p_rms_s": fit.residual[is_p].pow(2).mean() ** 0.5, "s_rms_s": fit.residual[~is_p].pow(2).mean() ** 0.5,
                 "warnings": "; ".join(sorted({type(w.message).__name__ for w in caught}))})


for draw in range(DRAWS):
    off = np.random.default_rng(draw).normal(0, scatter)
    made_up = picks.assign(time=e.time.to_numpy() + pd.to_timedelta(seconds + off, unit="s"))
    for trials in TRIALS:
        invert("made up", draw, made_up, places.assign(elevation=0.0), trials)
invert("the operator's", 0, given["picks"], places, TRIALS[-1])
r.write(pd.DataFrame(rows), "known_model", {"off_percent": 2, "largest_off_percent": 2, "deeper_km": 2, "p_rms_s": 4, "s_rms_s": 4})
