# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare Hypoinverse (seis) locations with the SCSN origins."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
from common import OUT, load_tables, plot_data, xy

clean = load_tables("tables_clean")
tab = pd.read_pickle(OUT / "hypo_origin_table.pkl").query("preferred")
scsn = clean.origins.query("preferred").set_index("event_id")
h = tab.set_index("event_id")
j = scsn[["time", "latitude", "longitude", "depth", "standard_error"]].join(
    h[
        [
            "time",
            "latitude",
            "longitude",
            "depth",
            "standard_error",
            "quality",
            "remark",
            "depth_datum",
            "horizontal_uncertainty",
            "depth_uncertainty",
        ]
    ],
    rsuffix="_h",
    how="inner",
)
x0, y0 = xy(j.latitude, j.longitude)
x1, y1 = xy(j.latitude_h, j.longitude_h)
j["dh_km"] = np.hypot(x1 - x0, y1 - y0)
j["dz_km"] = (j.depth_h - j.depth) / 1000
j["dt_s"] = (j.time_h - j.time).dt.total_seconds()
j["dx_km"], j["dy_km"] = x1 - x0, y1 - y0
j.to_pickle(OUT / "hypo_vs_scsn.pkl")
q = lambda s: {
    k: round(float(v), 3) for k, v in s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()
}
res = {
    "n": len(j),
    "dh_km": q(j.dh_km),
    "dz_km": q(j.dz_km),
    "dt_s": q(j.dt_s),
    "dx_median_km": float(j.dx_km.median()),
    "dy_median_km": float(j.dy_km.median()),
    "rms_scsn": q(j.standard_error),
    "rms_hypo": q(j.standard_error_h),
    "depth_scsn_km": q(j.depth / 1000),
    "depth_hypo_km": q(j.depth_h / 1000),
    "frac_dh_lt_1km": float((j.dh_km < 1).mean()),
    "frac_absdz_lt_1km": float((j.dz_km.abs() < 1).mean()),
    "quality": j.quality.value_counts().to_dict(),
    "erh_median_m": float(j.horizontal_uncertainty.median()),
    "erz_median_m": float(j.depth_uncertainty.median()),
    "datum_median_m": float(j.depth_datum.median()),
}
json.dump(res, open(OUT / "hypo_vs_scsn.json", "w"), indent=1)
print(json.dumps(res, indent=1))

plot_data(
    "hypo_vs_scsn",
    horizontal=j.dh_km.clip(upper=5),
    vertical=j.dz_km.clip(-6, 6),
    scsn=j.depth / 1000,
    hypo=j.depth_h / 1000,
)
