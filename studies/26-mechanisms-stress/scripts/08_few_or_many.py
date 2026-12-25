# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Ten moment tensors or three times as many mechanisms from first motions? The direction of
compression from both in the draws that have both, and from the true mechanisms of the same ten
events, which shows what so few events can give at best.

Writes results/few_or_many.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {("truth", 0): "true mechanisms, all", ("ratios", 12): "HASH, S/P ratios too, 12 stations", ("polarities", 12): "HASH, polarities, 12 stations",
         ("tensor", 12): "ISOLA, 2 km around"}
towards = case.VOLUMES.set_index("volume").shmax
stress = pd.read_csv(RESULTS / "stress.csv").query("way == 'default' and grades == 'all' and draw <= @case.TENSOR_DRAWS")
rows = [dict(draw=s.draw, volume=s.volume, source=NAMES[s.source, s.stations], mechanisms=s.mechanisms, shmax=s.shmax_azimuth, stated=s.shmax_uncertainty)
        for s in stress.itertuples() if (s.source, s.stations) in NAMES]
for draw in range(1, case.TENSOR_DRAWS + 1):
    events = truth.events(draw)
    side = truth.located(draw, events).x.lt(0).map({True: "west", False: "east"})  # by the place found, as in 04_stress.py
    large = events.mw.notna()
    for volume, g in events[large].groupby(side[large]):
        out = user.stress(g)
        rows.append(dict(draw=draw, volume=volume, source="true mechanisms, ISOLA's events", mechanisms=len(g), shmax=out["shmax_azimuth"], stated=out["shmax_uncertainty"]))
table = pd.DataFrame(rows)
table["off"] = abs(angles.turned(table.shmax, table.volume.map(towards)))
out = table.groupby("source", sort=False).agg(volumes=("off", "size"), mechanisms=("mechanisms", "median"), median=("off", "median"),
                                              worst_tenth=("off", lambda x: x.quantile(0.9)), median_stated=("stated", "median")).reset_index()
out.to_csv(RESULTS / "few_or_many.csv", index=False, float_format="%.4g")
print(out.round(2).to_string(index=False))
