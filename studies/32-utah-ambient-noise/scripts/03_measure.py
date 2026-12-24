# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Phase velocities of every pair, from stacks of 1, 3, 6 and 12 months. Nothing published goes in but
the three layers of Song et al. (1996). Written to data/measured/velocities.csv: the whole year in all
settings, and data/measured/shorter.csv: the shorter stacks with the defaults. Neither is committed, as
a velocity of a pair and a median difference can tell the published velocity of that pair."""
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import seis
import seis.waveform as wf
from seis import surface
from seis.core import velocity

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from utah import DATA, MEASURED, OUT, PERIODS, chosen_months, pair_name, song  # noqa: E402

KEPT = ["pair", "velocity_type", "period", "velocity", "uncertainty", "distance", "snr", "n_wavelengths",
        "cycles_from_reference", "cycles_settled"]
DIGITS = dict(velocity=2, uncertainty=2, distance=0, snr=1, n_wavelengths=2, cycles_from_reference=3)
inventory = seis.read_inventory(DATA / "stations.xml")
months = [f"{m:%Y-%m}" for m in chosen_months()]
stacks = {m: pickle.loads((OUT / "stacks" / f"{m}.pickle").read_bytes()) for m in months}


def measure(stack, model, **options):
    """The curves of all pairs, and how many of them have warnings of each kind."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        curves = surface.measure_dispersion(stack, PERIODS, stations=inventory, velocity_model=model, **options)
    ends = [i.str.split("..", regex=False).str[0] for i in (curves.source_seed_id, curves.seed_id)]
    curves["pair"] = [pair_name(a, b) for a, b in zip(*ends, strict=True)]
    return curves[KEPT], [str(w.message) for w in said]


def second_model(curves):
    """The mean Earth of the settled curves: what a user has after the first round."""
    good = curves[(curves.velocity_type == "phase") & curves.cycles_settled]
    by_period = good.groupby("period").velocity
    mean = by_period.agg(["mean", "std", "size"]).query("size >= 5").reset_index()
    mean = pd.DataFrame(dict(wave="rayleigh", velocity_type="phase", period=mean.period, velocity=mean["mean"],
                             uncertainty=np.hypot(mean["std"] / np.sqrt(mean["size"]), 0.005 * mean["mean"])))
    tops = np.arange(0.0, 60_000.0, 2_000.0)
    layers = song().iloc[np.searchsorted(song().depth, tops, "right") - 1].assign(depth=tops)
    return surface.invert_dispersion(mean, layers)[0]


start = time.perf_counter()
year = wf.stack(seis.Spool(list(stacks.values())))[0]
MEASURED.mkdir(exist_ok=True)
runs, said = {}, {}
runs["defaults"], said["defaults"] = measure(year, song())
two = {"min_wavelengths": 2.0}
runs["2 wavelengths"], said["2 wavelengths"] = measure(year, song(), settings=two)
runs["slower waves"], said["slower waves"] = measure(year, song(), settings=two, velocities=(1500.0, 5000.0))
own = second_model(runs["defaults"])
runs["second model"], said["second model"] = measure(year, own, settings=two, velocities=(1500.0, 5000.0))
pd.concat(runs, names=["run"]).reset_index("run").round(DIGITS).to_csv(MEASURED / "velocities.csv", index=False)
pd.DataFrame([(run, text) for run, texts in said.items() for text in texts], columns=["run", "warning"]).to_csv(
    OUT / "warnings.csv", index=False)
own[["depth", "vp", "vs", "density", "vs_uncertainty"]].to_csv(OUT / "second_model.csv", index=False)

shorter = {}
for n in (1, 3, 6, 12):
    for first in range(0, len(months) - n + 1, n):  # one after the other, without overlap
        part = wf.stack(seis.Spool([stacks[m] for m in months[first : first + n]]))[0]
        shorter[n, months[first]], _ = measure(part, song())
shorter = pd.concat(shorter, names=["n_months", "first_month"]).reset_index(["n_months", "first_month"])
shorter[shorter.velocity_type == "phase"].drop(columns="velocity_type").round(DIGITS).to_csv(
    MEASURED / "shorter.csv", index=False)
print(f"{len(runs['defaults'])} velocities with the defaults, {time.perf_counter() - start:.0f} s")
