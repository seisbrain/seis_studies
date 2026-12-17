# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog summary from the ComCat CSV of the Trona box: counts, magnitudes,
completeness (maximum curvature + 0.2), b-value (Aki-Utsu MLE), time series, bursts."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("data/comcat.csv", parse_dates=["time"])
eq = d[d.type == "earthquake"].copy()
res = {"n_all": len(d), "n_eq": len(eq), "types": d.type.value_counts().to_dict(),
       "mag_types": eq.magType.value_counts().to_dict(),
       "mag_min": eq.mag.min(), "mag_max": eq.mag.max()}
ml = eq[eq.magType == "ml"].mag
bins = np.arange(-1.0, 4.6, 0.1)
h, _ = np.histogram(ml, bins=bins - 0.05)
mc_maxc = round(bins[np.argmax(h)], 1)
mc = round(mc_maxc + 0.2, 1)
def bvalue(m, mc, dm=0.01):
    m = m[m >= mc - dm / 2]
    b = np.log10(np.e) / (m.mean() - (mc - dm / 2))
    return b, b / np.sqrt(len(m)), len(m)   # Aki (1965) MLE, Shi & Bolt-like simple error
b, db, nb = bvalue(ml.to_numpy(), mc)
res.update(mc_maxc=mc_maxc, mc=mc, b=b, b_err=db, n_above_mc=nb)
# time series and bursts: daily counts above Mc, burst = day with > median + 5 MAD
day = eq[eq.mag >= mc].set_index("time").resample("1D").size()
thr = day.median() + 5 * (day - day.median()).abs().median() + 3
bursts = day[day > thr]
res["daily_median"] = float(day.median()); res["burst_threshold"] = float(thr)
res["bursts"] = {str(k.date()): int(v) for k, v in bursts.items()}
big = eq.sort_values("mag", ascending=False).head(8)
res["largest"] = big[["time", "latitude", "longitude", "depth", "mag", "magType", "id"]].astype(str).to_dict("records")
res["depth_quantiles_km"] = eq.depth.quantile([0.05, 0.5, 0.95]).round(2).to_dict()
half = eq.time.dt.year.astype(str) + "H" + ((eq.time.dt.month > 6) + 1).astype(str)
res["mc_maxc_by_half_year"] = {k: round(float(bins[np.argmax(np.histogram(g.mag, bins=bins - 0.05)[0])]), 1) for k, g in eq[eq.magType == "ml"].groupby(half)}
res["rate_per_day"] = len(eq) / 730.0
json.dump(res, open("results/catalog_summary.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))

fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
a = ax[0, 0]
a.semilogy(bins[:-1], h, "o", ms=3, label="incremental")
cum = (ml.to_numpy()[:, None] >= bins[None, :]).sum(0)
a.semilogy(bins, cum, "-", label="cumulative")
x = np.linspace(mc, 4.5, 10); a.semilogy(x, nb * 10 ** (-b * (x - mc)), "k--", lw=1, label=f"b = {b:.2f} ± {db:.2f}")
a.axvline(mc, color="C3", lw=1, label=f"Mc = {mc}")
a.set(xlabel="ML", ylabel="number", title="Magnitude-frequency (ComCat ML)"); a.legend(fontsize=8)
a = ax[0, 1]
a.plot(eq.time, eq.mag, ".", ms=2, color="0.4")
a2 = a.twinx(); a2.plot(eq.sort_values("time").time, np.arange(len(eq)), color="C0"); a2.set_ylabel("cumulative number", color="C0")
a.set(ylabel="M", title="Magnitude and cumulative count")
import matplotlib.dates as mdates
loc = mdates.AutoDateLocator(); a.xaxis.set_major_locator(loc); a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
a = ax[1, 0]
day.plot(ax=a, lw=0.7); a.axhline(thr, color="C3", lw=0.8, ls="--")
a.set(ylabel=f"events/day (M ≥ {mc})", xlabel="", title="Daily rate; dashed: burst threshold")
a = ax[1, 1]
a.hist(eq.depth, bins=np.arange(-1, 18, 0.5), orientation="horizontal", color="0.5"); a.invert_yaxis()
a.set(xlabel="number", ylabel="depth (km, ComCat)", title="ComCat depth distribution")
fig.savefig("fig/catalog_summary.png", dpi=150)
