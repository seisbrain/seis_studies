# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""seis beside the original programs, on what this study used.

- `seis.synthetic.specfem2d`, which made the records, against SPECFEM2D on the same mesh with the same
  time steps, for one blow over each ground (runs of 01_simulate.py).
- `seis.surface.dispersion` against srfdis96: the layers below each place of the cable, which gave the
  truth, and the profiles found over basin and hill in the first draw, whose curves the inversion uses.

Writes results/element_sides.csv (the places at the sides of elements, by either element),
results/oracle_summary.csv: what was compared, the number of values (for motion, of places), how
many are within the tolerance, the largest relative difference and the tolerance;
results/oracle_missing.csv: the velocities that one of the two programs does not give; and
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


def corners(mesh, e):
    """x and depth of the corners of the top element of column e: (above or below, left or right). The sides of
    columns lean where the mesh follows the outline of the basin."""
    return mesh.x[:2, e:e + 2], mesh.depth[:2, e:e + 2]


def at(mesh, e, across, down):
    """The place (x, depth) of local coordinates, -1 to 1, in the top element of column e."""
    share = np.outer([1 - down, 1 + down], [1 - across, 1 + across]) / 4
    return tuple(float((share * c).sum()) for c in corners(mesh, e))


def local(mesh, e, x, depth):
    """The local coordinates of a place in that element, by Newton's method; beyond -1 to 1 it is outside."""
    (xs, zs), now = corners(mesh, e), np.zeros(2)
    for _ in range(30):
        (a, b), h, v = now, np.array([-1, 1]), np.array([-1, 1])
        left, up = np.array([1 - a, 1 + a]), np.array([1 - b, 1 + b])
        slopes = np.array([[up @ c @ h, v @ c @ left] for c in (xs, zs)]) / 4
        now = now + np.linalg.solve(slopes, np.subtract((x, depth), at(mesh, e, a, b)))
    return now


def holders(mesh, x, depth):
    """For each place the column of the top element that holds it, and how far across that it lies."""
    found = []
    for q, z in zip(x, depth):
        guess = np.searchsorted(mesh.x[0], q) - 1
        around = [e for e in (guess, guess - 1, guess + 1) if 0 <= e < mesh.x.shape[1] - 1]
        across = [local(mesh, e, q, z)[0] for e in around]
        best = int(np.argmin(np.maximum(np.abs(across), 1)))
        found.append((around[best], across[best]))
    return np.array([e for e, _ in found]), np.array([a for _, a in found])


def motions(name):
    """seis's and the original's, (place, along or up, sample), over the largest of the original; seis's run, and that largest."""
    ours, theirs = (np.load(simulate.path_of(name, simulate.PROOF, v)) for v in ("", "original"))
    a, b = (np.stack([f["along"], f["up"]], axis=1).astype(float) for f in (ours, theirs))
    return a / np.abs(b).max(), b / np.abs(b).max(), ours, np.abs(b).max()


def port():
    """One blow over each ground: the largest difference over the largest sample of all. The original may put
    a place close to the side of an element into its neighbour; seis takes the element that holds the place.
    So the places within 1 % of an element's width of a side have a row of their own; see `carried_on`."""
    rows = []
    for name in case.GROUNDS:
        a, b, ours, _ = motions(name)
        close = np.abs(holders(ground.mesh(name, simulate.PROOF), ours["x"], ours["depth"])[1]) > 0.98
        for which, some in (("inside elements", ~close), ("at their sides", close)):
            if some.any():
                off = np.abs(a[some] - b[some]).max((1, 2))  # of each place
                rows.append(dict(what=f"motion, {name}, {simulate.PROOF}: places {which}", values=off.size,
                                 within=int((off <= 1e-6).sum()), largest=float(off.max()), tolerance=1e-6))
    return rows


def carried_on(name):
    """The motion that seis has at the 25 points of the element beside each place close to a side, carried
    on to the place by that element's polynomial, as the original does it. `seis` and `carried_on` are how far
    seis's own motion and this one are from the original's; `check` is how far the same polynomial is from
    seis's own motion at the places of the cable inside that element, which it must give. The original does
    not say which element it took, so this shows what explains a difference; it is no second chance to pass.
    Keeps the runs in data/beside/."""
    mesh, (a, b, ours, size) = ground.mesh(name, simulate.PROOF), motions(name)
    x, depth = ours["x"], ours["depth"]
    holder, across = holders(mesh, x, depth)
    close = np.flatnonzero(np.abs(across) > 0.98)
    beside = holder[close] + np.sign(across[close]).astype(int)
    inside = (beside >= 0) & (beside < mesh.x.shape[1] - 1)
    close, beside = close[inside], beside[inside]
    points = np.array([-1.0, -np.sqrt(3 / 7), 0.0, np.sqrt(3 / 7), 1.0])  # Gauss-Lobatto-Legendre
    there = np.array([at(mesh, e, s, d) for e in beside for d in points for s in points])

    def weights(t):
        return np.array([np.prod([(t - q) / (p - q) for q in points if q != p]) for p in points])

    path = STUDY / "data" / "beside" / f"{name}.npz"
    path.parent.mkdir(exist_ok=True)
    motion = None
    if path.exists():
        with np.load(path) as f:
            if str(f["made_from"]) == str(ours["made_from"]) and np.array_equal(f["there"], there):
                motion = f["motion"]
    if motion is None:
        patch = sf2.simulate(mesh, simulate.pushes(mesh, simulate.PROOF)[1], pd.DataFrame(there, columns=["x", "depth"]),
                             duration=case.DURATION, sampling_rate=case.RATE)
        motion = patch.data.reshape(len(close), 25, 2, -1)[:, :, ::-1]  # along, up
        np.savez(path, motion=motion, there=there, made_from=ours["made_from"])
    motion = motion / size
    rows = []
    for q, e, m in zip(close, beside, motion):
        def carried(place):
            s, d = local(mesh, e, x[place], depth[place])
            return np.einsum("k,kcs->cs", np.outer(weights(d), weights(s)).ravel(), m)

        within = np.flatnonzero((holder == e) & (np.abs(across) <= 0.98))
        rows.append(dict(ground=name, x=x[q], from_side=(1 - abs(across[q])) / 2, seis=np.abs(a[q] - b[q]).max(),
                         carried_on=np.abs(carried(q) - b[q]).max(), check=max(np.abs(carried(w) - a[w]).max() for w in within)))
    return pd.DataFrame(rows)


def compared(what, ours, theirs, half_space):
    """The velocities of both; and those of one program alone, by whether they are as fast as the S waves
    of the half-space (to the original's step of STEP), beyond which there is no surface wave."""
    ours, theirs, half_space = (np.array(v, float) for v in (ours, theirs, half_space))
    has, theirs_has = np.isfinite(ours), np.isfinite(theirs)
    both = has & theirs_has
    missing = dict(what=what, asked=ours.size, both=int(both.sum()), neither=int((~has & ~theirs_has).sum()),
                   original_alone=int((~has & theirs_has).sum()),
                   of_these_faster_than_half_space=int((~has & (theirs >= half_space)).sum()),
                   seis_alone=int((has & ~theirs_has).sum()),
                   of_these_within_a_step_of_half_space=int((~theirs_has & (ours < half_space) & (ours > half_space - truth.STEP)).sum()))
    return row(what, ours[both], theirs[both], 1e-4), missing


def curves_below():
    ours, theirs, half_space = [], [], []
    for x in np.arange(100.0, 1901.0, 200.0):
        for name in ("flat", "both"):
            for f in truth.FREQUENCIES[::4]:
                layers = truth.damped(ground.layers(name, x), f)
                a = original.dispersion(layers, [1 / f], n_modes=2, velocity_step=truth.STEP)
                b = surface.dispersion(layers, [1 / f], n_modes=2).query("velocity_type == 'phase'")
                a, b = (t.set_index("mode").velocity.reindex([0, 1]) for t in (a, b))
                theirs += list(a)
                ours += list(b)
                half_space += [layers.vs.iloc[-1]] * 2
    return compared("curves, layers below the cable", ours, theirs, half_space)


def curves_found():
    profiles = pd.read_csv(STUDY / "data" / "profiles.csv").query("ground == 'both' and draw == 0 and window == 400 and blows == 'near'")
    ours, theirs, half_space = [], [], []
    for _, p in profiles.groupby("x"):
        vp = earth.vp_from_vs(p.vs.to_numpy())
        model = p[["depth_min", "vs"]].assign(vp=vp, density=earth.density_from_vp(vp)).round(3)
        periods = 1 / np.geomspace(3.0, 10.0, 8)[::-1]
        theirs += list(original.dispersion(model, periods, velocity_step=truth.STEP).velocity)
        ours += list(surface.dispersion(model, periods).query("velocity_type == 'phase'").velocity)
        half_space += [model.vs.iloc[-1]] * len(periods)
    return compared("curves, profiles found", ours, theirs, half_space)


def verdicts(table, sides, missing):
    """The verdict on each program. A difference in motion is the documented one (deviation 14 in seis's
    PORTING.md of SPECFEM2D) if the element beside the place gives the original's motion within the same
    tolerance. That on srfdis96 is of the velocities that both programs give."""
    out = {}
    for program, what in (("specfem2d", "motion, "), ("srfdis96", "curves, ")):
        t = table[table.what.str.startswith(what)]
        out[program] = dict(tolerance=float(t.tolerance.max()), values=int(t["values"].sum()), within=int(t.within.sum()),
                            largest=float(t.largest.max()), verdict="agrees within tolerance")
    missed, one = sides[sides.seis > 1e-6], out["specfem2d"]
    if one["within"] < one["values"]:
        explained = int((missed.carried_on <= 1e-6).sum())
        one |= dict(beyond=one["values"] - one["within"], explained=explained, largest_by_the_element_beside=float(missed.carried_on.max()),
                    verdict="differs: " + ("documented deviation" if explained == one["values"] - one["within"] else "not explained"))
    if out["srfdis96"]["within"] < out["srfdis96"]["values"]:
        out["srfdis96"]["verdict"] = "differs: not explained"
    out["srfdis96"] |= {k: int(missing[k].sum()) for k in missing.columns if k != "what"}
    return out


def main():
    with ProcessPoolExecutor(min(case.WORKERS, len(BESIDE))) as pool:
        sides = pd.concat(pool.map(carried_on, BESIDE))
    shown = sides.assign(x=sides.x.map("{:.1f}".format))
    shown.to_csv(STUDY / "results" / "element_sides.csv", index=False, float_format="%.3g")
    missed = sides[sides.seis > 1e-6]
    print(sides.to_string(index=False))
    explained = dict(what="motion: the places outside the tolerance, by the element beside", values=len(missed),
                     within=int((missed.carried_on <= 1e-6).sum()), largest=float(missed.carried_on.max()), tolerance=1e-6)
    below, found = curves_below(), curves_found()
    table, missing = pd.DataFrame([*port(), explained, below[0], found[0]]), pd.DataFrame([below[1], found[1]])
    missing.to_csv(STUDY / "results" / "oracle_missing.csv", index=False)
    table.to_csv(STUDY / "results" / "oracle_summary.csv", index=False, float_format="%.3g")
    print(table.to_string(index=False))
    print(missing.T.to_string())
    found = verdicts(table, sides, missing)
    (STUDY / "results" / "oracle_tolerances.json").write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
