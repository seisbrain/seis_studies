# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare Hypoinverse (seis) locations with the SCSN origins."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

clean = load_tables("tables_clean"); tab = pd.read_pickle(OUT / "hypo_origin_table.pkl").query("preferred")
scsn = clean.origins.query("preferred").set_index("event_id")
h = tab.set_index("event_id")
j = scsn[["time", "latitude", "longitude", "depth", "standard_error"]].join(
    h[["time", "latitude", "longitude", "depth", "standard_error", "quality", "remark", "depth_datum", "horizontal_uncertainty", "depth_uncertainty"]], rsuffix="_h", how="inner")
x0, y0 = xy(j.latitude, j.longitude); x1, y1 = xy(j.latitude_h, j.longitude_h)
j["dh_km"] = np.hypot(x1 - x0, y1 - y0); j["dz_km"] = (j.depth_h - j.depth) / 1000
j["dt_s"] = (j.time_h - j.time).dt.total_seconds()
j["dx_km"], j["dy_km"] = x1 - x0, y1 - y0
j.to_pickle(OUT / "hypo_vs_scsn.pkl")
q = lambda s: {k: round(float(v), 3) for k, v in s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()}
res = {"n": len(j), "dh_km": q(j.dh_km), "dz_km": q(j.dz_km), "dt_s": q(j.dt_s),
       "dx_median_km": float(j.dx_km.median()), "dy_median_km": float(j.dy_km.median()),
       "rms_scsn": q(j.standard_error), "rms_hypo": q(j.standard_error_h),
       "depth_scsn_km": q(j.depth / 1000), "depth_hypo_km": q(j.depth_h / 1000),
       "frac_dh_lt_1km": float((j.dh_km < 1).mean()), "frac_absdz_lt_1km": float((j.dz_km.abs() < 1).mean()),
       "quality": j.quality.value_counts().to_dict(), "erh_median_m": float(j.horizontal_uncertainty.median()),
       "erz_median_m": float(j.depth_uncertainty.median()), "datum_median_m": float(j.depth_datum.median())}
json.dump(res, open(OUT / "hypo_vs_scsn.json", "w"), indent=1)
print(json.dumps(res, indent=1))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
ax[0].hist(j.dh_km.clip(upper=5), bins=50, color="0.4"); ax[0].set(xlabel="epicentre shift (km, clipped at 5)", ylabel="events", title="seis Hypoinverse − SCSN: epicentre")
ax[1].hist(j.dz_km.clip(-6, 6), bins=60, color="0.4"); ax[1].set(xlabel="depth difference (km, + deeper)", title="depth")
bins = np.arange(-2, 18, 0.5)
ax[2].hist(j.depth / 1000, bins=bins, orientation="horizontal", histtype="step", lw=1.5, label="SCSN")
ax[2].hist(j.depth_h / 1000, bins=bins, orientation="horizontal", histtype="step", lw=1.5, label="seis Hypoinverse (HK)")
ax[2].invert_yaxis(); ax[2].set(xlabel="events", ylabel="depth (km b.s.l.)", title="depth distribution"); ax[2].legend(fontsize=8)
fig.savefig(FIG / "hypo_vs_scsn.png", dpi=150)
