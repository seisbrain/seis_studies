# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The S velocity under the area, from the mean curve of our velocities and from that of the published
ones at the same pairs, each from two start models. Written to results/{mean_curves,profiles}.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from seis import surface
from seis.core import velocity

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from published import against, published  # noqa: E402
from utah import MEASURED, OUT, song  # noqa: E402

both = against(pd.read_csv(MEASURED / "velocities.csv").query("run == '2 wavelengths' and velocity_type == 'phase'"), published())
both = both[both.cycles_settled]


def mean_curve(column):
    """The mean over the pairs. Its uncertainty is that of a mean of so many pairs, which differ as the Earth
    under them does, and 0.5 % for what they have in common."""
    of = both.groupby("period")[column].agg(["mean", "std", "size"]).query("size >= 5").reset_index()
    error = np.hypot(of["std"] / np.sqrt(of["size"]), 0.005 * of["mean"])
    return pd.DataFrame(dict(wave="rayleigh", velocity_type="phase", period=of.period, velocity=of["mean"],
                             uncertainty=error, n_pairs=of["size"]))


tops = np.arange(0.0, 60_000.0, 2_000.0)
line = np.interp(tops, [0.0, 40_000.0], [3_000.0, 4_400.0])  # the start of seis's guide
vp = velocity.vp_from_vs(line)
starts = {
    "Song et al.": song().iloc[np.searchsorted(song().depth, tops, "right") - 1].assign(depth=tops).reset_index(drop=True),
    "straight line": velocity.layered_model(tops, vp, line, density=velocity.density_from_vp(vp)),
}
curves, profiles = [], []
for of, column in (("seis", "velocity"), ("published", "velocity_published")):
    curve = mean_curve(column)
    for start, layers in starts.items():
        model, fit = surface.invert_dispersion(curve, layers, vs_uncertainty=400.0, smoothing_length=10_000.0,
                                               settings={"spherical": True})
        print(of, start, "misfit", round(model.attrs["rms_misfit"], 2), "converged", model.attrs["converged"])
        profiles.append(model[["depth", "vp", "vs", "density", "vs_uncertainty", "start_vs"]].assign(
            of=of, start=start, misfit=model.attrs["rms_misfit"], converged=model.attrs["converged"]))
        curves.append(fit[["period", "velocity", "uncertainty", "n_pairs", "predicted"]].assign(of=of, start=start))
pd.concat(curves).round(2).to_csv(OUT / "mean_curves.csv", index=False)
pd.concat(profiles).round(3).to_csv(OUT / "profiles.csv", index=False)
