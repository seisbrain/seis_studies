# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The exact dispersion curves of the layers right below each place, by srfdis96.

Writes results/true_curves.csv: the phase velocity (m/s) of the lowest MODES modes, for the middle of
every stretch and each ground. srfdis96 knows no damping: each frequency gets the velocities that the
damped ground has there, as in study 24.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402
from seis.test.reference import surface  # noqa: E402  (runs the original program)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FREQUENCIES = np.geomspace(case.FREQUENCIES[0], case.FREQUENCIES[1], 40)
MODES = 6
STEP = 0.5  # m/s, of the search for modes: the usual 5 m/s can miss two that are close


def damped(layers, frequency):
    faster = np.log(frequency / (case.HIGHEST / 2.5)) / np.pi
    return layers.assign(vp=layers.vp * (1 + faster / layers.qp), vs=layers.vs * (1 + faster / layers.qs))


def curves(layers):
    rows = []
    for f in FREQUENCIES:
        table = damped(layers, f).rename(columns={"depth": "top"})
        got = surface.dispersion(table, [1 / f], n_modes=MODES, velocity_step=STEP)
        rows += [dict(mode=int(m), frequency=f, velocity=v) for m, v in zip(got["mode"], got.velocity)]
    return pd.DataFrame(rows).dropna()


def main():
    centres = np.arange(case.WINDOWS[0] / 2, case.CABLE["length"] - case.WINDOWS[0] / 2 + 1, case.MOVED)
    places = {}
    for name in case.GROUNDS:
        for x in centres:
            layers = ground.layers(name, x)
            places.setdefault(layers.round(2).to_csv(), (layers, []))[1].append((name, x))
    with ProcessPoolExecutor(case.WORKERS) as pool:
        found = list(pool.map(curves, [layers for layers, _ in places.values()]))
    out = pd.concat([c.assign(ground=name, x=x) for c, (_, at) in zip(found, places.values()) for name, x in at])
    out = out[["ground", "x", "mode", "frequency", "velocity"]].sort_values(["ground", "x", "mode", "frequency"])
    out.round({"frequency": 4, "velocity": 1}).to_csv(RESULTS / "true_curves.csv", index=False)
    print(len(places), "different places,", len(out), "velocities")


if __name__ == "__main__":
    main()
