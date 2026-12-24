# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""seis beside the original programs, on what this study used.

- `seis.simulate.specfem2d`, which made the records, against SPECFEM2D on the same mesh with the same
  time steps, for one blow over each ground (runs of 01_simulate.py).
- `seis.surface.dispersion` against srfdis96: the layers below each place of the cable, which gave the
  truth, and the profiles found over basin and hill in the first draw, whose curves the inversion uses.

Writes results/oracle_summary.csv: what was compared, the number of values, how many are the same, the
largest relative difference and the tolerance.
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402
from seis import surface  # noqa: E402
from seis.core import velocity  # noqa: E402
from seis.test.reference import surface as original  # noqa: E402

simulate, truth = import_module("01_simulate"), import_module("03_truth")
STUDY = Path(__file__).resolve().parents[1]


def row(what, ours, theirs, tolerance):
    off = np.abs(ours / theirs - 1)
    return dict(what=what, values=off.size, within=int((off <= tolerance).sum()), largest=float(off.max()), tolerance=tolerance)


def port():
    """One blow over each ground: the largest difference over the largest sample of all. The original puts a
    place close to the side of an element into its neighbour and carries the neighbour's polynomial on to
    it (it prints local coordinates up to 1.01); seis takes the element that holds the place. So the
    places within 1 % of an element's width of a side have a row, and a tolerance, of their own."""
    rows = []
    for name in case.GROUNDS:
        ours, theirs = (np.load(simulate.path_of(name, simulate.PROOF, v)) for v in ("", "original"))
        a, b = (np.stack([f["along"], f["up"]], axis=1).astype(float) for f in (ours, theirs))
        a, b = a / np.abs(b).max(), b / np.abs(b).max()
        sides, x = ground.mesh(name, simulate.PROOF).x[0], ours["x"]
        i = np.searchsorted(sides, x) - 1
        close = np.minimum(x - sides[i], sides[i + 1] - x) < 0.01 * (sides[i + 1] - sides[i])
        for which, at, tolerance in (("inside elements", ~close, 1e-6), ("at their sides", close, 1e-4)):
            if at.any():
                off = np.abs(a[at] - b[at])
                rows.append(dict(what=f"motion, {name}, {simulate.PROOF}: places {which}", places=int(at.sum()), values=off.size,
                                 within=int((off <= tolerance).sum()), largest=float(off.max()), tolerance=tolerance))
    return rows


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
    table = pd.DataFrame([*port(), curves_below(), curves_found()])
    table.to_csv(STUDY / "results" / "oracle_summary.csv", index=False, float_format="%.3g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
