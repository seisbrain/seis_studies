# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Look for a systematic depth scaling between seis and the original's hypoDD.reloc.

Centres both solutions, fits seis's depth on the original's (slope through the origin) and
compares the centred differences east, north and in depth, before and after removing the scale."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
M_PER_DEG = 111_195.0  # metres per degree on a 6,371 km sphere
out = {}
for name in ("Hayward", "Calaveras"):
    t = pd.read_csv(STUDY / f"results/{name}.csv")
    lat0 = np.radians(t.reference_latitude.mean())

    def centred(lat, lon, depth):
        x = (lon - lon.mean()) * M_PER_DEG * np.cos(lat0)
        y = (lat - lat.mean()) * M_PER_DEG
        return x.to_numpy(), y.to_numpy(), (depth - depth.mean()).to_numpy()

    sx, sy, sz = centred(t.latitude, t.longitude, t.depth)
    rx, ry, rz = centred(t.reference_latitude, t.reference_longitude, t.reference_depth)
    slope = float((sz * rz).sum() / (rz * rz).sum())
    dz = sz - rz
    out[name] = dict(
        events=len(t),
        depth_slope=slope,
        median_abs_east_m=float(np.median(np.abs(sx - rx))),
        median_abs_north_m=float(np.median(np.abs(sy - ry))),
        depth_difference_quartiles_m=[float(q) for q in np.percentile(dz, [25, 50, 75])],
        median_abs_depth_m=float(np.median(np.abs(dz))),
        median_abs_depth_after_scale_m=float(np.median(np.abs(sz - slope * rz))),
        depth_difference_p99_m=float(np.percentile(np.abs(dz), 99)),
        relative_3d_p99_m=float(np.percentile(t.relative_m, 99)),
        relative_3d_max_m=float(t.relative_m.max()),
    )
(STUDY / "results/depth_scale.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
