# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth, by Computer Programs in Seismology: seismograms and dispersion curves of both sites.

Writes data/{shots,noise}-<site>.npz, results/true_curves.csv and results/solver_check.json.
Seismograms that are there already are kept if they were made from the same layers and distances.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import cps  # noqa: E402
import waves  # noqa: E402

RESULTS = waves.DATA.parent / "results"
S, N = case.SHOTS, case.NOISE
SHOT_LENGTH, NOISE_LENGTH = 4_000.0, 40_000.0  # see cps.seismograms
CHECKED = np.array([62.5, 201.3, 733.7, 1504.9, 3002.6])  # distances between those of the grid


def made_already(path, made_from):
    """Whether the file is there, and from the same layers, distances and samples."""
    if not path.exists():
        return False
    with np.load(path) as f:
        return "made_from" in f and str(f["made_from"]) == made_from


check = {}
for site in case.SITES:
    for kind, distances, d, length in (("shots", np.unique(waves.shot_distances()), S, SHOT_LENGTH),
                                       ("noise", case.DISTANCES, N, NOISE_LENGTH)):
        path = waves.DATA / f"{kind}-{site}.npz"
        made_from = case.SITES[site][1].to_json() + f" {d['rate']} {d['samples']} {length} {distances.tolist()}"
        if not made_already(path, made_from):
            found = cps.seismograms(site, distances, d["rate"], d["samples"], length)
            np.savez_compressed(path, distance=distances, velocity=found, made_from=made_from)
    # the seismograms between two distances, and with the next repeated source twice as far
    with np.load(waves.DATA / f"noise-{site}.npz") as f:
        given = waves.between(CHECKED, f["distance"]) @ f["velocity"]
    exact = cps.seismograms(site, CHECKED, N["rate"], N["samples"], 2 * NOISE_LENGTH)
    given, exact = (np.fft.irfft(np.fft.rfft(x) * waves.band(N["samples"], N["rate"]), N["samples"]) for x in (given, exact))
    check[site] = {f"{r:g} m": round(float(np.abs(a - b).max() / np.abs(b).max()), 5) for r, a, b in zip(CHECKED, given, exact)}
(RESULTS / "solver_check.json").write_text(json.dumps(
    {"what": "largest difference to seismograms computed at these distances themselves, with the repeated "
             "sources twice as far apart, as a part of the largest sample", "allowed": 0.03, **check}, indent=2) + "\n")
print(json.dumps(check))
if max(max(c.values()) for c in check.values()) > 0.03:
    sys.exit("the seismograms are not good enough")

curves = pd.concat([cps.true_curves(site) for site in case.SITES])
curves.round({"period": 6, "velocity": 2}).to_csv(RESULTS / "true_curves.csv", index=False)
