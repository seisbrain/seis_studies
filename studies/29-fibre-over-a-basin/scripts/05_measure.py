# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The user's work: for each stretch of the cable a dispersion curve, and S velocity by depth from it.

Reads data/observed/ only. Writes data/{curves,profiles}.csv and results/stretches.csv (a row for each
ground, draw, blows, length of the stretch and place: how many velocities, the misfit, warnings, and how
deep the soft ground goes in the profile).
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import observed  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FEWEST = 5  # velocities that an inversion is tried with


def one(name, draw):
    records = observed.Records(name, draw)
    curves, profiles, rows = [], [], []
    ways = ["near", "far"] + ["inside"] * (case.GROUNDS[name]["soft"] == "basin")
    for way, w in itertools.product(ways, case.WINDOWS):
        for start in np.arange(0, case.CABLE["length"] - w + 1, case.MOVED):
            key = dict(ground=name, draw=draw, blows=way, window=w, x=start + w / 2)
            curve, given = observed.caught(lambda: observed.curve(records, start, start + w, way))
            if curve is None:
                continue
            row = key | dict(velocities=len(curve), curve_warnings=" ".join(given))
            curves.append(curve[["period", "velocity", "uncertainty", "height"]].assign(**key))
            if len(curve) >= FEWEST:
                model, given = observed.caught(lambda: observed.profile(curve))
                profiles.append(model[["depth_min", "vs", "vs_uncertainty"]].assign(**key))
                row |= dict(longest_wave=(curve.velocity * curve.period).max(), profile_warnings=" ".join(given),
                            misfit=model.attrs["rms_misfit"], deepest=model.depth_min.max(), top_vs=model.vs.iloc[0],
                            soft_depth=observed.soft_depth(model),
                            soft_depth_1_5=observed.soft_depth(model, 1.5))
            rows.append(row)
    return pd.concat(curves), pd.concat(profiles) if profiles else pd.DataFrame(), pd.DataFrame(rows)


def main():
    jobs = [(name, draw) for name in case.GROUNDS for draw in range(case.DRAWS)]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        curves, profiles, rows = (pd.concat(t) for t in zip(*pool.map(one, *zip(*jobs))))
    curves.to_csv(STUDY / "data" / "curves.csv", index=False)
    profiles.to_csv(STUDY / "data" / "profiles.csv", index=False)
    rows.round(3).to_csv(STUDY / "results" / "stretches.csv", index=False)
    print(rows.groupby(["ground", "blows", "window"])[["velocities", "misfit", "longest_wave"]].median())


if __name__ == "__main__":
    main()
