# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog summary from the ComCat CSV of the Trona box: counts, magnitudes,
completeness (maximum curvature + 0.2), b-value (Aki-Utsu MLE), time series, bursts."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, OUT, plot_data
import numpy as np, pandas as pd

d = pd.read_csv(ROOT / "data/comcat.csv", parse_dates=["time"])
eq = d[d.type == "earthquake"].copy()
res = {
    "n_all": len(d),
    "n_eq": len(eq),
    "types": d.type.value_counts().to_dict(),
    "mag_types": eq.magType.value_counts().to_dict(),
    "mag_min": eq.mag.min(),
    "mag_max": eq.mag.max(),
}
ml = eq[eq.magType == "ml"].mag
bins = np.arange(-1.0, 4.6, 0.1)
h, _ = np.histogram(ml, bins=bins - 0.05)
mc_maxc = round(bins[np.argmax(h)], 1)
mc = round(mc_maxc + 0.2, 1)


def bvalue(m, mc, dm=0.01):
    m = m[m >= mc - dm / 2]
    b = np.log10(np.e) / (m.mean() - (mc - dm / 2))
    return (
        b,
        b / np.sqrt(len(m)),
        len(m),
    )  # Aki (1965) MLE, Shi & Bolt-like simple error


b, db, nb = bvalue(ml.to_numpy(), mc)
res.update(mc_maxc=mc_maxc, mc=mc, b=b, b_err=db, n_above_mc=nb)
# time series and bursts: daily counts above Mc, burst = day with > median + 5 MAD + 3
day = eq[eq.mag >= mc].set_index("time").resample("1D").size()
thr = day.median() + 5 * (day - day.median()).abs().median() + 3
bursts = day[day > thr]
res["daily_median"] = float(day.median())
res["burst_threshold"] = float(thr)
res["bursts"] = {str(k.date()): int(v) for k, v in bursts.items()}
big = eq.sort_values("mag", ascending=False).head(8)
res["largest"] = (
    big[["time", "latitude", "longitude", "depth", "mag", "magType", "id"]]
    .astype(str)
    .to_dict("records")
)
res["depth_quantiles_km"] = eq.depth.quantile([0.05, 0.5, 0.95]).round(2).to_dict()
half = eq.time.dt.year.astype(str) + "H" + ((eq.time.dt.month > 6) + 1).astype(str)
res["mc_maxc_by_half_year"] = {
    k: round(float(bins[np.argmax(np.histogram(g.mag, bins=bins - 0.05)[0])]), 1)
    for k, g in eq[eq.magType == "ml"].groupby(half)
}
res["rate_per_day"] = len(eq) / 730.0
json.dump(res, open(OUT / "catalog_summary.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))


plot_data(
    "catalog_summary",
    bins=bins,
    h=h,
    cum=(ml.to_numpy()[:, None] >= bins[None, :]).sum(0),
    mc=mc,
    b=b,
    db=db,
    nb=nb,
    dates=eq.time.astype(str),
    mag=eq.mag,
    days=day.index.astype(str),
    count=day.values,
    threshold=thr,
    depth=eq.depth,
)
