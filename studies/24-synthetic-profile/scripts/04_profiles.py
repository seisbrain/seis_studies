# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""From the curves to S velocity by depth, for every draw, start model and setting.

Writes results/profiles.csv, a row for each layer with the truth averaged over it (the half-space
at the bottom is left out: no wave tells where it ends), and results/runs.csv, a row for each run.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
from seis.core import earth  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
DAY = 60 * case.HOURS
#: Which curves go in: (kind of noise, minutes of it), and whether the shots do.
WAYS = {
    "shots": (None, 0, True), "line, 1 h": ("all around", 60, False), "line, day": ("all around", DAY, False),
    "shots and line": ("all around", DAY, True), "line, one side": ("one side", DAY, False),
}
SETTINGS = ("default", "smoother", "vp known")
SMOOTHER = ("shots", "line, day", "shots and line")  # the ways that are also run with other settings
#: The search often stops too early from the straight line with an hour of noise (section 4 of the
#: page): the same with the ground below the last layer 1.2 times as fast at the start.
FASTER = ("line, 1 h",)
EXACT = "exact curve"  # the true curve for all waves of the shots and the line: what is left is the method's


def exact(site):
    """The true curve from twice the spacing of the geophones to a third of the line of noise."""
    t = pd.read_csv(RESULTS / "true_curves.csv").query("velocity_type == 'phase' and mode == 0")
    t = t[t.site == site].sort_values("period")
    waves = np.geomspace(2 * np.diff(case.SHOTS["geophones"])[0], np.ptp(case.NOISE["line"]) / 3, 40)
    period = np.interp(waves, t.velocity * t.period, t.period)
    return pd.DataFrame(dict(velocity_type="phase", period=period, velocity=waves / period, uncertainty=0.0, wave="rayleigh", mode=0))


def known(model, site):
    """The start model with the site's true P velocities and densities, as from first arrivals."""
    layers = model.to_frame()
    tops, bottom = layers.depth_min, 1.15 * layers.depth_min.max()
    vp, density = (case.layer_mean(site, tops, bottom, c) for c in ("vp", "density"))
    # (where the S velocities at the start are too high for them, as fast as rock may have it)
    return model.replace(vp=np.maximum(vp, 1.5 * layers.vs), density=density)


def one(site, way, draw, start, setting, curve):
    model = measuring.start_model(curve, start)
    options = measuring.smoother(model) if setting == "smoother" else {}
    if setting == "vp known":
        model, options = known(model, site), dict(vp_rule="fixed")
    if setting == "faster below":
        vs = model.to_frame().vs.to_numpy(copy=True)
        vs[-1] *= 1.2
        vp = earth.vp_from_vs(vs)
        model = model.replace(vp=vp, vs=vs, density=earth.density_from_vp(vp))
    result, said = measuring.caught(lambda: measuring.inverted(curve, model, **options))
    found = result.layers
    labels = dict(site=site, way=way, draw=draw, start=start, setting=setting)
    tops = found.depth_min.to_numpy()
    layers = pd.DataFrame(dict(
        labels, layer=range(len(tops) - 1), top=tops[:-1], bottom=tops[1:], vs=found.vs[:-1],
        vs_uncertainty=found.vs_uncertainty[:-1], vs_resolution=found.vs_resolution[:-1],
        true=case.layer_mean(site, tops[:-1], tops[-1])))
    run = labels | dict(
        longest_wave=2 * tops[-1], misfit=found.attrs["rms_misfit"], converged=found.attrs["converged"],
        warnings=" ".join(s for s in said if s != "RiskySettingWarning"),
        vs30=case.mean_to(tops, found.vs, 30.0),
        true_vs30=case.mean_to(case.SITES[site][1].depth_min, case.SITES[site][1].vs, 30.0))
    return layers, run


def main():
    curves = pd.read_csv(RESULTS / "curves.csv").assign(wave="rayleigh", mode=0)
    jobs = []
    for site in case.SITES:
        jobs += [(site, EXACT, 0, start, setting, exact(site)) for start in measuring.STARTS for setting in SETTINGS]
        for draw in range(case.DRAWS):
            mine = curves[(curves.site == site) & (curves.draw == draw)]
            for way, (kind, minutes, with_shots) in WAYS.items():
                line = mine[(mine.what == "line") & (mine.kind == kind) & (mine.minutes == minutes)]
                curve = pd.concat([mine[mine.what == "shots"][:None if with_shots else 0], line]).reset_index(drop=True)
                if len(line) < 5 and kind:
                    print(f"{site}, {way}, draw {draw}: no curve")
                    continue
                settings = SETTINGS if way in SMOOTHER else ("default", "faster below") if way in FASTER else SETTINGS[:1]
                jobs += [(site, way, draw, start, setting, curve) for start in measuring.STARTS for setting in settings]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        layers, runs = zip(*pool.map(one, *zip(*jobs)))
    pd.concat(layers).round({"top": 2, "bottom": 2, "vs": 1, "vs_uncertainty": 1, "vs_resolution": 3, "true": 1}).to_csv(
        RESULTS / "profiles.csv", index=False)
    runs = pd.DataFrame(runs).round({"longest_wave": 1, "misfit": 3, "vs30": 1, "true_vs30": 1})
    runs.to_csv(RESULTS / "runs.csv", index=False)


if __name__ == "__main__":
    main()
