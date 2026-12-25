# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The curves of each line, from each shot alone and from all of them at once.

defaults          the guide's two calls without options: the strongest ridge
defaults, amplitudes  the same with `normalize=None`: a strong channel counts more than a weak one
guided            a `guide` point for each mode, lower peaks (`min_height`), shorter and longer waves
guided, amplitudes    the same with `normalize=None`

results/picks.csv: the picks at the paper's frequencies. results/runs.csv: how far each curve goes.
results/curves.csv: the mean over the shots where three or more have a value, with their standard
deviation (`shots`: how many); and the curve from the images of all shots at once (`shots`: all).
results/short_waves.csv: how high the ridge of the shortest published waves is in each image.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import others  # noqa: E402
import records  # noqa: E402
import seis  # noqa: E402
from seis import surface  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
WAYS = ("defaults", "defaults, amplitudes", "guided", "guided, amplitudes")
BEST = "guided, amplitudes"


def image_of(patch, way):
    return patch.dispersion_phase_shift(case.SPEEDS, **case.IMAGE, normalize=None if "amplitudes" in way else "phase")


def picked(image, way, array):
    """{mode: (picks, names of the warnings)}; the strongest ridge of the defaults is mode 0."""
    options = {0: {}} if way.startswith("defaults") else {
        mode: dict(guide=(1 / f, v), min_height=0.3, wavelength_min=case.ARRAYS[array][1], wavelength_max=case.LONGEST)
        for mode, (f, v) in case.GUIDE.items()}
    found = {}
    for mode, given in options.items():
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            curve = surface.pick_dispersion(image, **given)
        found[mode] = curve, sorted({w.category.__name__ for w in told})
    return found


def at_frequencies(curve):
    """The picks at the paper's frequencies: between two picks next to each other, no gap filled."""
    f, v = 1 / curve.period.to_numpy(), curve.velocity.to_numpy()
    order = np.argsort(f)
    f, v = f[order], v[order]
    k = np.searchsorted(f, case.FREQUENCIES)
    inside = (k > 0) & (k < len(f))
    if len(f):
        near = np.diff(f, prepend=-np.inf, append=np.inf)[k] < 1.5 * case.IMAGE["approx_resolution"]
        inside &= near
    return pd.DataFrame(dict(frequency=case.FREQUENCIES[inside], velocity=np.interp(case.FREQUENCIES[inside], f, v) if inside.any() else []))


def mean_curves(picks):
    """Over the shots, each counting once."""
    by = picks.groupby([c for c in ("way", "array", "mode", "frequency") if c in picks], sort=False).velocity
    mean = by.agg(velocity="mean", std="std", median="median", shots="size").reset_index()
    return mean[mean.shots >= case.LEAST_SHOTS]


def over_shared_shots(picks, other):
    """The means of two tables of picks over the shots that both have, and how far apart they are (%)."""
    keys = ["mode", "frequency"]
    both = picks.assign(frequency=picks.frequency.round(2)).merge(
        other.assign(frequency=other.frequency.round(2)), on=["source", "offset", *keys], suffixes=("", "_other"))
    mean = both.groupby(keys).agg(velocity=("velocity", "mean"), velocity_other=("velocity_other", "mean"), shots=("velocity", "size")).reset_index()
    return mean[mean.shots >= case.LEAST_SHOTS].assign(off=lambda t: 100 * (t.velocity / t.velocity_other - 1).abs())


def short_waves(images, array):
    """In how many shots the published fundamental mode has a peak within 5 %, and how high it is;
    and the same 12 % beside it, where no wave is expected."""
    published = others.CURVES.query("array == @array and mode == 0 and frequency > 30")
    rows = []
    for f, v in zip(published.frequency, published.velocity):
        height = {"there": [], "beside": []}
        for image in images:
            column = image.data[:, np.argmin(np.abs(image.get_array("frequency") - f))]
            column = column / column.max()
            top = np.flatnonzero((column[1:-1] >= column[:-2]) & (column[1:-1] > column[2:])) + 1
            for where, speed in (("there", v), ("beside", 1.12 * v)):
                near = top[np.abs(case.SPEEDS[top] / speed - 1) < 0.05]
                height[where].append(column[near].max() if len(near) else 0.0)
        rows.append(dict(array=array, frequency=f, wave=v / f, shots=len(images), median_height=np.median(height["there"]),
                         median_height_beside=np.median(height["beside"]), over_min_height=int((np.array(height["there"]) >= 0.3).sum())))
    return rows


def main():
    picks, runs, together, short = [], [], [], []
    for array in case.ARRAYS:
        patches = [records.shot(array, *shot) for shot in case.shots()]
        for way in WAYS:
            images = [image_of(patch, way) for patch in patches]
            for (source, offset), image in [*zip(case.shots(), images), (("all", 0), seis.spool(images))]:
                for mode, (curve, told) in picked(image, way, array).items():
                    what = dict(way=way, array=array, source=source, offset=offset, mode=mode)
                    waves = curve.velocity * curve.period
                    runs.append(what | dict(picks=len(curve), first=1 / curve.period.max(), last=1 / curve.period.min(),
                                            shortest=waves.min(), longest=waves.max(), warnings=" ".join(told)))
                    (together if source == "all" else picks).append(at_frequencies(curve).assign(**what))
        short += short_waves(images, array)  # of the last way
    order = ["way", "array", "source", "offset", "mode", "frequency", "velocity"]
    picks, together = (pd.concat(t, ignore_index=True)[order] for t in (picks, together))
    picks.round({"frequency": 3, "velocity": 1}).to_csv(RESULTS / "picks.csv", index=False)
    pd.DataFrame(runs).round(2).to_csv(RESULTS / "runs.csv", index=False)
    pd.DataFrame(short).round(2).to_csv(RESULTS / "short_waves.csv", index=False)
    curves = pd.concat([mean_curves(picks[picks.way.str.startswith("guided")]), together.assign(shots="all")], ignore_index=True)
    curves = curves[["way", "array", "mode", "frequency", "velocity", "std", "median", "shots"]]
    curves.round({"frequency": 3, "velocity": 1, "std": 1, "median": 1}).to_csv(RESULTS / "curves.csv", index=False)
    print(curves.assign(all=curves.shots == "all").groupby(["all", "way", "array", "mode"], sort=False)
          .agg(frequencies=("frequency", "size"), first=("frequency", "min"), last=("frequency", "max")).to_string())


if __name__ == "__main__":
    main()
