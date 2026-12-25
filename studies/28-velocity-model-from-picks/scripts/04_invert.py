# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Find a velocity model from each draw of the picks, in both earths, from each first model.

As a user would: Hypoinverse locates the catalog with the first model; the events with enough picks
and stations all round (case.FEWEST_PICKS, case.WIDEST_GAP) go into `invert_velocity_model`. Runs:

    default   as it comes
    held      the velocities of the first model held (uncertainties of 0): its station delays alone
    clean     without the picks that the first run finds more than case.WRONG_PICK off, as the guide says
    wide      from one velocity only: uncertainties of 30 % in place of the default 10 %
    half 1, 2 two halves of the events, drawn at random (3D earth and good first model only, as those below)
    west, east two halves by place
    higher    all tops of layers but the first 1 km higher, as the guide says, and
    deeper    1 km deeper
    all       all events, also those outside the network and with few picks

Writes results/models.csv (a row for each layer), results/runs.csv (a row for each run),
results/delays.csv, and for the original program (40_velest.py) and the tables, not committed,
data/hypocentres.parquet, the events that went in, before and after (`clean`: after that run), and
data/fit.parquet, their picks.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
events = pd.read_csv(STUDY / "results" / "events.csv")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
KEEP = ["depth", "vp", "vp_uncertainty", "vp_spread", "vp_resolution", "vs", "vs_uncertainty", "vs_spread", "vs_resolution"]

models, runs, delays, places, fits = [], [], [], [], []


def one(catalog, first, key, **options):
    """One run of the inversion; its tables are kept under `key`."""
    found, row = running.invert(catalog, stations, first, **options)
    model = found.layers.rename(columns={"depth_min": "depth"})
    true_vp, true_vs = case.mean_by_depth(model.depth.to_numpy())
    models.append(model[KEEP].assign(true_vp=true_vp, true_vs=true_vs, **key))
    delays.append(found.delays.assign(**key))
    runs.append(key | row)
    return found


for earth in ("layers", "3d"):
    for draw in range(1, case.DRAWS + 1):
        began = time.time()
        picks = running.tables(running.read_picks(earth, draw), events.event[events.use == "catalog"])
        for name, (_, vp, vs) in case.first_models().items():
            first = running.layers(vp, vs)
            located = running.quietly(running.hypo.locate, picks, stations, first)[0].catalog
            taken = located.select(running.chosen(located))
            key = dict(earth=earth, draw=draw, first=name)
            found = one(taken, first, key | dict(run="default"))
            places += [running.origins(c).assign(when=when, **key) for when, c in (("before", taken), ("after", found.catalog))]
            fit = found.fit
            fits.append(fit[["event_id", "station", "phase", "residual", "uncertainty"]].assign(**key))
            one(taken, first, key | dict(run="held"), vp_uncertainty=0.0, vs_uncertainty=0.0)
            wrong = fit.pick_id[fit.residual.abs() > case.WRONG_PICK]
            found = one(taken.replace(picks=taken.picks[~taken.picks.resource_id.isin(wrong)]), first, key | dict(run="clean"))
            places.append(running.origins(found.catalog).assign(when="clean", **key))
            if name == "one":
                one(taken, first, key | dict(run="wide"), vp_uncertainty=0.3 * vp, vs_uncertainty=0.3 * vs)
            if name == "good" and earth == "3d":
                half = np.random.default_rng([case.SEED, 3, draw]).permutation(taken.events.event_id)
                one(taken.select(half[::2]), first, key | dict(run="half 1"))
                one(taken.select(half[1::2]), first, key | dict(run="half 2"))
                o = running.origins(taken)
                west = o.longitude < o.longitude.median()
                one(taken.select(o.event[west]), first, key | dict(run="west"))
                one(taken.select(o.event[~west]), first, key | dict(run="east"))
                for run, move in (("higher", -1000.0), ("deeper", 1000.0)):
                    one(taken, first.replace(depth_min=case.TOPS + move * (case.TOPS > 0)), key | dict(run=run))
                one(located, first, key | dict(run="all"))
        print(f"{earth} {draw}: {time.time() - began:.0f} s", flush=True)

key = ["earth", "draw", "first", "run"]
models = pd.concat(models)
models[key + [c for c in models if c not in key]].round(4).to_csv(STUDY / "results" / "models.csv", index=False)
pd.DataFrame(runs).round(4).to_csv(STUDY / "results" / "runs.csv", index=False)
delays = pd.concat(delays)
delays[key + [c for c in delays if c not in key]].round(5).to_csv(STUDY / "results" / "delays.csv", index=False)
places = errors(pd.concat(places, ignore_index=True), events, case.to_xy)
places.merge(events[["event", "group"]], on="event").to_parquet(STUDY / "data" / "hypocentres.parquet", index=False)
pd.concat(fits).to_parquet(STUDY / "data" / "fit.parquet", index=False)
