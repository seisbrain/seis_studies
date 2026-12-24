# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""seis beside the original programs, on what this study used.

- `seis.simulate.specfem2d` on the mesh, time step and places of one run of SPECFEM2D: the first
  blow over basin and hill.
- `seis.surface.dispersion` against srfdis96: the layers below each place of the cable, which gave the
  truth, and the profiles found over basin and hill in the first draw, whose curves the inversion uses.

Writes results/oracle_summary.csv: what was compared, the number of values, how many are the same, the
largest relative difference and the tolerance.
"""

import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

os.environ["RAYON_NUM_THREADS"] = str(case.WORKERS)  # the results are the same for any number
import ground  # noqa: E402
import seis.simulate.specfem2d as sf2  # noqa: E402
from seis import surface  # noqa: E402
from seis.core import velocity  # noqa: E402
from seis.test.reference import surface as original  # noqa: E402

simulate, truth = import_module("01_simulate"), import_module("03_truth")
STUDY = Path(__file__).resolve().parents[1]


def row(what, ours, theirs, tolerance, whole=False):
    """`whole`: differences over the largest value of all, for records that pass zero."""
    size = np.abs(theirs).max() if whole else np.abs(theirs)
    off = np.abs(ours - theirs) / size
    return dict(what=what, values=off.size, within=int((off <= tolerance).sum()), largest=float(off.max()), tolerance=tolerance)


def port():
    source = next(iter(case.BLOWS))
    mesh = ground.mesh("both")
    x, depth = simulate.places(mesh)
    patch = sf2.simulate(mesh, simulate.pushes(mesh, source)[1], pd.DataFrame({"x": x, "depth": depth}),
                         duration=case.DURATION, sampling_rate=case.RATE)
    with np.load(simulate.MOTION / f"both-{source.replace(' ', '_')}.npz") as f:
        theirs = np.stack([f["up"], f["along"]], axis=1).reshape(patch.shape).astype(float)
    return row("motion, basin and hill, one blow", patch.data, theirs, 1e-6, whole=True)  # kept in single precision


def curves_below():
    ours, theirs = [], []
    for x in np.arange(100.0, 1901.0, 200.0):
        for name in ("flat", "both"):
            for f in truth.FREQUENCIES[::4]:
                layers = truth.damped(ground.layers(name, x), f)
                a = original.dispersion(layers.rename(columns={"depth": "top"}), [1 / f], n_modes=2, velocity_step=truth.STEP)
                b = surface.dispersion(layers, [1 / f], n_modes=2).query("velocity_type == 'phase'")
                both = a.merge(b, on="mode", suffixes=("", "_seis")).dropna(subset=["velocity", "velocity_seis"])
                theirs += list(both.velocity)
                ours += list(both.velocity_seis)
    return row("curves, layers below the cable", np.array(ours), np.array(theirs), 1e-4)


def curves_found():
    profiles = pd.read_csv(STUDY / "data" / "profiles.csv").query("ground == 'both' and draw == 0 and window == 400 and blows == 'near'")
    ours, theirs = [], []
    for _, p in profiles.groupby("x"):
        vp = velocity.vp_from_vs(p.vs.to_numpy())
        model = pd.DataFrame(dict(depth=p.depth.to_numpy(), vp=vp, vs=p.vs.to_numpy(), density=velocity.density_from_vp(vp)))
        periods = 1 / np.geomspace(3.0, 10.0, 8)[::-1]
        a = original.dispersion(model.rename(columns={"depth": "top"}), periods, velocity_step=truth.STEP)
        b = surface.dispersion(model, periods).query("velocity_type == 'phase'")
        ok = a.velocity.notna().to_numpy() & b.velocity.notna().to_numpy()
        theirs += list(a.velocity.to_numpy()[ok])
        ours += list(b.velocity.to_numpy()[ok])
    return row("curves, profiles found", np.array(ours), np.array(theirs), 1e-4)


def main():
    table = pd.DataFrame([curves_below(), curves_found(), port()])
    table.to_csv(STUDY / "results" / "oracle_summary.csv", index=False, float_format="%.3g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
