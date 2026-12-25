# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The stress of each volume and draw, from the true mechanisms and from those found, in three ways;
and that of two random halves of each volume, which have the same stress.

The user divides the events by the place found, at the line halfway between the two volumes.
Writes results/stress.csv and results/halves.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
KEPT = ["s1_azimuth", "s1_plunge", "s1_uncertainty", "shmax_azimuth", "shmax_uncertainty", "phi", "phi_uncertainty", "misfit_angle",
        "condition_number", "plane_spread"]
FEWEST = 6  # mechanisms for two halves
found = pd.concat([pd.read_parquet(RESULTS / "mechanisms.parquet"), pd.read_parquet(RESULTS / "tensors.parquet")], ignore_index=True)
rows, halves = [], []


def values(s):
    return {k: (s[k] if s is not None else np.nan) for k in KEPT}


for draw in range(1, case.DRAWS + 1):
    rng = np.random.default_rng([case.SEED, draw, 6])
    side = truth.located(draw, truth.events(draw)).set_index("event").x.lt(0).map({True: "west", False: "east"})
    sources = {("truth", 0, "all"): truth.events(draw)}
    for (way, stations), g in found[found.draw == draw].groupby(["way", "stations"], sort=False):
        sources[way, stations, "all"] = g
        if way in ("polarities", "ratios"):
            sources[way, stations, "A and B"] = g[g.quality.isin(["A", "B"])]
    for (source, stations, grades), m in sources.items():
        label = dict(draw=draw, source=source, stations=stations, grades=grades)
        volume = m.event.map(side)
        for v in case.VOLUMES.volume:
            mine = m[volume == v]
            for way, options in user.STRESS_WAYS.items():
                s = user.stress(mine, **options)
                rows.append(label | dict(volume=v, way=way, mechanisms=len(mine)) | values(s))
                if len(mine) >= FEWEST:
                    mixed = rng.permutation(len(mine))
                    for half, take in enumerate(np.array_split(mixed, 2)):
                        s = user.stress(mine.iloc[np.sort(take)], **options)
                        halves.append(label | dict(volume=v, way=way, half=half, mechanisms=len(take)) | values(s))
        both, damping = user.stress_field(m, volume) if len(m) else ({}, np.nan)
        for v in case.VOLUMES.volume:
            rows.append(label | dict(volume=v, way="field", mechanisms=int((volume == v).sum()), damping=damping) | values(both.get(v)))
    print("draw", draw, flush=True)

for name, table in (("stress", rows), ("halves", halves)):
    pd.DataFrame(table).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.5g")
