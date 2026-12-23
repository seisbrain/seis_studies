# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""S velocity by depth from the curves of the NanZee cable, as in the paper.

From this study's curves and from the published ones, and from two start models. Two things are
varied apart from each other: the P velocities of the start model (`start_vp`: `rock`, which is seis's
`vp_from_vs`, or `measured`, from the borehole), and how P velocity and density then follow the S
velocity (`vp_rule`: `brocher`, the default, or `fixed`). With all three modes, as in the paper, and,
to see what the higher ones do, with the fundamental mode alone. results/profiles.csv: the layers.
results/profile_runs.csv: how well each fits, whether its search came to an end, and what seis warned
of when the start model was made and in the search.
results/references.csv: the fundamental mode that the borehole's layers and the paper's median
profile would have, beside the measured one.
"""

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from seis import surface  # noqa: E402
from seis.core import velocity  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BOREHOLE = pd.read_csv(HERE / "borehole.csv")

FURTHER_ERROR = 0.01   # added to the uncertainty of each velocity, as the guide does
DEPTH, LAYERS = 30.0, 20  # m: the depth of the paper's profile
FIRST = 0.75           # m: a quarter of the shortest wave of the cable, 3 m
TOPS = np.r_[0.0, np.cumsum(np.linspace(FIRST, 2 * DEPTH / LAYERS - FIRST, LAYERS))]  # the last begins at 30 m


def at_borehole(column, depth):
    """What was measured there; above 1 m and below 21 m the nearest value goes on."""
    k = np.searchsorted(BOREHOLE.top, depth, side="right") - 1
    return BOREHOLE[column].to_numpy(float)[np.maximum(k, 0)]


def start_model(curves, kind, start_vp):
    """The two start models of seis's page on surface waves: 1.1 times the phase velocity at a third
    of its wavelength (`curve`), or one straight line, 200 m/s at the top and 700 m/s at 30 m (`line`).
    The density goes with the P velocities: from them for `rock`, 1900 kg/m³ for `measured`."""
    middle = np.r_[(TOPS[1:] + TOPS[:-1]) / 2, TOPS[-1]]
    if kind == "curve":
        lowest = curves[curves["mode"] == 0].assign(third=lambda c: c.velocity * c.period / 3).sort_values("third")
        vs = np.interp(middle, lowest.third, 1.1 * lowest.velocity)
    else:
        vs = np.interp(middle, [0.0, 30.0], [200.0, 700.0])
    if start_vp == "measured":  # the start must be a solid, so where it is too fast vp goes up with it
        vp = np.maximum(at_borehole("vp", middle), 1.5 * vs)
        return velocity.layered_model(TOPS, vp, vs, density=np.full(len(vs), 1900.0))
    vp = velocity.vp_from_vs(vs)
    return velocity.layered_model(TOPS, vp, vs, density=velocity.density_from_vp(vp))


def curves_of(origin):
    if origin == "published":
        c = pd.read_csv(HERE / "published_curves.csv").query("array == 'nanzee'")
    else:
        c = pd.read_csv(RESULTS / "curves.csv").query("array == 'nanzee' and way == 'guided, amplitudes' and shots != 'all'")
    return pd.DataFrame(dict(wave="rayleigh", velocity_type="phase", mode=c["mode"], period=1 / c.frequency,
                             velocity=c.velocity, uncertainty=np.hypot(c["std"], FURTHER_ERROR * c.velocity)))


def references():
    """The two profiles that the results are compared with, with the borehole's P velocities."""
    published = pd.read_csv(HERE / "published_curves.csv").query("array == 'nanzee' and mode == 0")
    paper, tops = pd.read_csv(HERE / "published_vs.csv"), np.arange(0.0, 30.0)
    vs = {"borehole": (np.r_[0.0, BOREHOLE.top[1:]], BOREHOLE.vs.to_numpy(float)), "paper": (tops, np.interp(tops + 0.5, paper.depth, paper.vs))}
    out = published[["frequency", "velocity"]].rename(columns={"velocity": "measured"})
    for name, (top, v) in vs.items():
        vp = np.maximum(at_borehole("vp", top + 0.5), 1.5 * v)
        curve = surface.dispersion(velocity.layered_model(top, vp, v, density=np.full(len(v), 1900.0)), np.sort(1 / out.frequency.to_numpy()))
        curve = curve.query("velocity_type == 'phase' and mode == 0")
        out[name] = np.interp(1 / out.frequency, curve.period, curve.velocity)
    return out


def main():
    layers, runs = [], []
    for origin in ("this study", "published"):
        for modes in ("all", "fundamental"):
            curves = curves_of(origin)
            if modes == "fundamental":
                curves = curves[curves["mode"] == 0]
            for start_vp, rule, start in itertools.product(("rock", "measured"), ("brocher", "fixed"), ("curve", "line")):
                with warnings.catch_warnings(record=True) as told:
                    warnings.simplefilter("always")
                    begin = start_model(curves, start, start_vp)
                    before = len(told)
                    model, fit = surface.invert_dispersion(curves, begin, vp_rule=rule)
                kinds = [" ".join(sorted({w.category.__name__ for w in some})) for some in (told[:before], told[before:])]
                what = dict(curves=origin, modes=modes, start_vp=start_vp, vp_rule=rule, start=start)
                bottom = np.r_[model.depth.to_numpy()[1:], np.inf]
                layers.append(model[["depth", "vp", "vs", "density", "vs_uncertainty", "start_vs"]].assign(bottom=bottom, **what))
                runs.append(what | dict(velocities=len(fit), misfit=model.attrs["rms_misfit"], converged=model.attrs["converged"],
                                        iterations=model.attrs["iterations"], warnings_start=kinds[0], warnings_search=kinds[1]))
    layers = pd.concat(layers).rename(columns={"depth": "top"})
    layers[["curves", "modes", "start_vp", "vp_rule", "start", "top", "bottom", "vp", "vs", "density", "vs_uncertainty", "start_vs"]].round(3).to_csv(
        RESULTS / "profiles.csv", index=False)
    runs = pd.DataFrame(runs).round(3)
    runs.to_csv(RESULTS / "profile_runs.csv", index=False)
    print(runs.to_string(index=False))
    known = references().round(1)
    known.to_csv(RESULTS / "references.csv", index=False)
    print(known.to_string(index=False))


if __name__ == "__main__":
    main()
