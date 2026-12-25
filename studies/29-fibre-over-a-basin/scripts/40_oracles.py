# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""seis beside the original programs, on what this study used.

- `seis.synthetic.specfem2d`, which made the records, against SPECFEM2D on the same mesh with the same
  time steps, for one blow over each ground (runs of 01_simulate.py).
- `seis.surface.dispersion` against srfdis96: the layers below each place of the cable, which gave the
  truth, and the profiles found over basin and hill in the first draw, whose curves the inversion uses.

Writes results/element_sides.csv (the places at the sides of elements, by either element),
results/oracle_summary.csv: what was compared, the number of values (for motion, of places), how
many are within the tolerance, the largest relative difference and the tolerance; and
results/oracle_tolerances.json: the same for each program, with the verdict.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402
import seis.synthetic.specfem2d as sf2  # noqa: E402
from seis import surface  # noqa: E402
from seis.core import earth  # noqa: E402
from seis.test.reference import surface as original  # noqa: E402

simulate, truth = import_module("01_simulate"), import_module("03_truth")
STUDY = Path(__file__).resolve().parents[1]
BESIDE = ("hill", "basin", "both")  # the grounds with places outside the tolerance


def row(what, ours, theirs, tolerance):
    off = np.abs(ours / theirs - 1)
    return dict(what=what, values=off.size, within=int((off <= tolerance).sum()), largest=float(off.max()), tolerance=tolerance)


def port():
    """One blow over each ground: the largest difference over the largest sample of all. The original puts a
    place close to the side of an element into its neighbour and carries the neighbour's polynomial on to
    it (it prints local coordinates up to 1.01); seis takes the element that holds the place. So the
    places within 1 % of an element's width of a side have a row of their own; see `carried_on`."""
    rows = []
    for name in case.GROUNDS:
        ours, theirs = (np.load(simulate.path_of(name, simulate.PROOF, v)) for v in ("", "original"))
        a, b = (np.stack([f["along"], f["up"]], axis=1).astype(float) for f in (ours, theirs))
        a, b = a / np.abs(b).max(), b / np.abs(b).max()
        sides, x = ground.mesh(name, simulate.PROOF).x[0], ours["x"]
        i = np.searchsorted(sides, x) - 1
        close = np.minimum(x - sides[i], sides[i + 1] - x) < 0.01 * (sides[i + 1] - sides[i])
        for which, at in (("inside elements", ~close), ("at their sides", close)):
            if at.any():
                off = np.abs(a[at] - b[at]).max((1, 2))  # of each place
                rows.append(dict(what=f"motion, {name}, {simulate.PROOF}: places {which}", values=off.size,
                                 within=int((off <= 1e-6).sum()), largest=float(off.max()), tolerance=1e-6))
    return rows


def carried_on(name):
    """The motion that seis has at the points of the elements beside the places close to a side, carried
    on to these places as the original does it. How far seis's own motion and this one are from the
    original's, a row for each place. The original does not say which element it took, so this shows
    what explains a difference; it is no second chance to pass. Keeps the run in data/motion/."""
    source, mesh = simulate.PROOF, ground.mesh(name, simulate.PROOF)
    ours, theirs = (np.load(simulate.path_of(name, source, v)) for v in ("", "original"))
    sides, x, depth = mesh.x[0], ours["x"], ours["depth"]
    i = np.searchsorted(sides, x) - 1
    at = 2 * (x - sides[i]) / (sides[i + 1] - sides[i]) - 1  # across the element, -1 to 1
    close = np.flatnonzero(np.abs(at) > 0.98)
    beside = i[close] + np.sign(at[close]).astype(int)
    inside = (beside >= 0) & (beside < len(sides) - 1)
    close, beside = close[inside], beside[inside]
    points = np.array([-1.0, -np.sqrt(3 / 7), 0.0, np.sqrt(3 / 7), 1.0])  # Gauss-Lobatto-Legendre

    def weights(t):
        return np.array([np.prod([(t - q) / (p - q) for q in points if q != p]) for p in points])

    def edge(row, e, t):
        return mesh.depth[row, e] * (1 - t) / 2 + mesh.depth[row, e + 1] * (1 + t) / 2

    there, share = [], []
    for q, e in zip(close, beside):
        a, b = sides[e], sides[e + 1]
        across = 2 * (x[q] - a) / (b - a) - 1
        down = 2 * (depth[q] - edge(0, e, across)) / (edge(1, e, across) - edge(0, e, across)) - 1
        there += [(a + (t + 1) * (b - a) / 2, edge(0, e, t) + (d + 1) / 2 * (edge(1, e, t) - edge(0, e, t))) for d in points for t in points]
        share.append(np.outer(weights(down), weights(across)).ravel())
    path, there = simulate.path_of(name, source, "beside"), np.array(there)
    if path.exists():
        with np.load(path) as f:
            motion = f["motion"] if str(f["made_from"]) == str(ours["made_from"]) and np.array_equal(f["there"], there) else None
    else:
        motion = None
    if motion is None:
        patch = sf2.simulate(mesh, simulate.pushes(mesh, source)[1], pd.DataFrame(there, columns=["x", "depth"]),
                             duration=case.DURATION, sampling_rate=case.RATE)
        motion = patch.data.reshape(len(close), 25, 2, -1)[:, :, ::-1]  # along, up
        np.savez(path, motion=motion, there=there, made_from=ours["made_from"])
    carried = np.einsum("pk,pkcs->pcs", np.array(share), motion)
    b = np.stack([theirs["along"], theirs["up"]], axis=1).astype(float)
    a = np.stack([ours["along"], ours["up"]], axis=1).astype(float)
    own, other = (np.abs(v - b[close]).max((1, 2)) / np.abs(b).max() for v in (a[close], carried))
    return pd.DataFrame(dict(ground=name, x=x[close], from_side=(1 - np.abs(at[close])) / 2, seis=own, carried_on=other))


def curves_below():
    ours, theirs = [], []
    for x in np.arange(100.0, 1901.0, 200.0):
        for name in ("flat", "both"):
            for f in truth.FREQUENCIES[::4]:
                layers = truth.damped(ground.layers(name, x), f)
                a = original.dispersion(layers, [1 / f], n_modes=2, velocity_step=truth.STEP)
                b = surface.dispersion(layers, [1 / f], n_modes=2).query("velocity_type == 'phase'")
                both = a.merge(b, on="mode", suffixes=("", "_seis")).dropna(subset=["velocity", "velocity_seis"])
                theirs += list(both.velocity)
                ours += list(both.velocity_seis)
    return row("curves, layers below the cable", np.array(ours), np.array(theirs), 1e-4)


def curves_found():
    profiles = pd.read_csv(STUDY / "data" / "profiles.csv").query("ground == 'both' and draw == 0 and window == 400 and blows == 'near'")
    ours, theirs = [], []
    for _, p in profiles.groupby("x"):
        vp = earth.vp_from_vs(p.vs.to_numpy())
        model = p[["depth_min", "vs"]].assign(vp=vp, density=earth.density_from_vp(vp)).round(3)
        periods = 1 / np.geomspace(3.0, 10.0, 8)[::-1]
        a = original.dispersion(model, periods, velocity_step=truth.STEP)
        b = surface.dispersion(model, periods).query("velocity_type == 'phase'")
        ok = a.velocity.notna().to_numpy() & b.velocity.notna().to_numpy()
        theirs += list(a.velocity.to_numpy()[ok])
        ours += list(b.velocity.to_numpy()[ok])
    return row("curves, profiles found", np.array(ours), np.array(theirs), 1e-4)


def verdicts(table, sides):
    """The verdict on each program. A difference in motion is the documented one (deviation 14 in seis's
    PORTING.md of SPECFEM2D) if the place is at the side of an element, and the element beside it brings
    seis's motion at least ten times closer to the original's."""
    out = {}
    for program, what in (("specfem2d", "motion, "), ("srfdis96", "curves, ")):
        t = table[table.what.str.startswith(what)]
        out[program] = dict(tolerance=float(t.tolerance.max()), values=int(t["values"].sum()), within=int(t.within.sum()),
                            largest=float(t.largest.max()), verdict="agrees within tolerance")
    missed, one = sides[sides.seis > 1e-6], out["specfem2d"]
    if one["within"] < one["values"]:
        shown = len(missed) == one["values"] - one["within"] and (missed.carried_on < missed.seis / 10).all()
        one |= dict(beyond=len(missed), within_by_the_element_beside=int((missed.carried_on <= 1e-6).sum()),
                    least_times_closer=float((missed.seis / missed.carried_on).min()),
                    verdict="differs: documented deviation" if shown else "differs: not explained")
    if out["srfdis96"]["within"] < out["srfdis96"]["values"]:
        out["srfdis96"]["verdict"] = "differs: not explained"
    return out


def main():
    with ProcessPoolExecutor(min(case.WORKERS, len(BESIDE))) as pool:
        sides = pd.concat(pool.map(carried_on, BESIDE))
    sides.to_csv(STUDY / "results" / "element_sides.csv", index=False, float_format="%.3g")
    missed = sides[sides.seis > 1e-6]
    print(sides.to_string(index=False))
    explained = dict(what="motion: the places outside the tolerance, by the element beside", values=len(missed),
                     within=int((missed.carried_on <= 1e-6).sum()), largest=float(missed.carried_on.max()), tolerance=1e-6)
    table = pd.DataFrame([*port(), explained, curves_below(), curves_found()])
    table.to_csv(STUDY / "results" / "oracle_summary.csv", index=False, float_format="%.3g")
    print(table.to_string(index=False))
    found = verdicts(table, sides)
    (STUDY / "results" / "oracle_tolerances.json").write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
