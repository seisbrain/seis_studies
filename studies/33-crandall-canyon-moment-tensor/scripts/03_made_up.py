# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Made-up events at the place of the collapse, recorded by its 16 stations, with real noise and an earth
that is not the model: how often is an earthquake taken for a collapse, and a collapse for an earthquake?"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
from case import ELEMENTS, EVENTS, OUT, RATE, WINDOW, matrix  # noqa: E402
from invert import catalog, elements, green, tensors  # noqa: E402
from others import CRACK, TENSORS  # noqa: E402
from seis import source  # noqa: E402

N = int(os.environ.get("N_EVENTS", 100))  # of each kind in each earth
PATHS = [-0.10, -0.05, 0.0, 0.05, 0.10]
# The velocities of the earth against the model's: the same, slower, faster, or for each station one of PATHS
EARTHS = {"the model": 0.0, "5 % slower": -0.05, "5 % faster": 0.05, "each path its own": None}
MOMENT = np.linalg.norm(matrix(TENSORS["collapse"])) / np.sqrt(2)  # of the paper's tensor, as seis counts it

stations, velocity, after = records.load("collapse")
origin = EVENTS.loc["collapse", "time"]
n = round(WINDOW * RATE)

# What each station records of the six elements, from one window before the origin time to one after it
basis = {(depth, change): elements("collapse", stations, depth, change, before=n)
         for depth in (1000.0, 9000.0) for change in PATHS}

draws = np.random.default_rng(33)
quiet = np.flatnonzero(after < -2 * WINDOW)  # where the noise of one event can begin
truths, noise_from, paths = [], [], []
for _ in range(N):
    strike, dip, rake = draws.uniform(0, 360), np.degrees(np.arccos(draws.uniform(0, 1))), draws.uniform(-180, 180)
    truths.append(source.double_couple_tensor(strike, dip, rake, MOMENT))
    noise_from.append(draws.choice(quiet))
    paths.append(draws.choice(PATHS, len(stations)))
crack = CRACK * MOMENT / (np.linalg.norm(matrix(CRACK)) / np.sqrt(2))
KINDS = {"earthquake at 1 km": (1000.0, truths), "earthquake at 9 km": (9000.0, truths),
         "closing crack at 1 km": (1000.0, [crack] * N)}

stores = {change: green("collapse", stations, change) for change in (0.0, -0.05, 0.05)}
names = [f"e{i:03d}" for i in range(N)]
events = catalog("collapse", names)
out = []
for kind, (depth, tensors_true) in KINDS.items():
    for earth, change in EARTHS.items():
        spools = {}
        for i, name in enumerate(names):
            own = paths[i] if change is None else np.full(len(stations), change)
            data = np.stack([np.einsum("cet,e->ct", basis[depth, c][s], tensors_true[i]) for s, c in enumerate(own)])
            data = data + velocity[..., noise_from[i] : noise_from[i] + 2 * n]
            spools[name] = records.spool(stations, data, origin - pd.Timedelta(seconds=WINDOW))
        for model, store in stores.items():
            for mode in ("full", "deviatoric") if model == 0 else ("full",):
                table = tensors(events, stations, spools, store, mode=mode)
                out.append(table.assign(kind=kind, earth=earth, model=model, mode=mode))
        print(kind, earth, flush=True)
truth = pd.DataFrame(truths, columns=ELEMENTS).assign(event_id=names)
columns = ["kind", "earth", "event_id", "model", "mode", "depth", "shift", "k", "t", "highest", "double_couple",
           "mw", "fit"]
pd.concat(out)[columns].round(4).to_csv(OUT / "made_up.csv", index=False)
truth.to_csv(OUT / "made_up_truth.csv", index=False)
