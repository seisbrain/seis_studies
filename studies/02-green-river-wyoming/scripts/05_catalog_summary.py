# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""ComCat catalog summary: types, magnitudes, depths, rate, magnitude-frequency, the large events."""

import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import DATA, DETAIL_START, FIG, OUT, permit_polygons, in_polygon
import pandas as pd

c = pd.read_csv(DATA / "comcat" / "comcat.csv", parse_dates=["time"])
c["time"] = c["time"].dt.tz_localize(None)
summary = {"n_events": len(c), "types": c.type.value_counts().to_dict(),
           "mag_types": c.magType.str.lower().value_counts().to_dict(), "networks": c.net.value_counts().to_dict()}
eq = c[~c.type.isin(["explosion", "quarry blast", "mining explosion"])].copy()
# which permit area
perm = []
polys = permit_polygons()
for r in eq.itertuples():
    names = [p[1] or p[2] for p in polys if any(in_polygon([r.longitude], [r.latitude], ring)[0] for ring in p[3])]
    perm.append(";".join(names))
eq["permit"] = perm
eq["shallow"] = eq.depth < 5.0  # ComCat km
summary["n_eq_or_collapse"] = len(eq)
summary["deep_events_gt10km"] = eq[eq.depth > 10][["time", "latitude", "longitude", "depth", "mag", "id"]].astype(str).to_dict("records")
summary["depth_km_percentiles"] = np.percentile(eq.depth, [5, 25, 50, 75, 95]).round(2).tolist()
rec = eq[eq.time >= DETAIL_START]
summary["detail_window"] = {"n": len(rec), "depth_km_percentiles": np.percentile(rec.depth, [5, 25, 50, 75, 95]).round(2).tolist(),
                            "frac_depth_negative": float((rec.depth < 0).mean()), "mag_min": float(rec.mag.min()), "mag_max": float(rec.mag.max())}


# Magnitudes as integer tenths, so that bin edges are exact. (Corrected and
# rerun after the first run, whose floating-point bins gave Mc 3.15 and left
# out the magnitudes of exactly 3.1; see the note on the study page.)
def mc_maxc(tenths):
    """Maximum curvature: the most frequent magnitude, in tenths."""
    values, counts = np.unique(tenths, return_counts=True)
    return int(values[np.argmax(counts)])


def b_aki(tenths, mc):
    """Aki-Utsu b with the half-bin correction, for magnitudes >= mc (tenths)."""
    above = tenths[tenths >= mc]
    b = np.log10(np.e) / (above.mean() / 10 - (mc - 0.5) / 10)
    return float(b), float(b / np.sqrt(len(above))), int(len(above))


for name, sub in (("all", eq), ("since_2018_08", rec)):
    tenths = np.rint(sub.mag.to_numpy() * 10).astype(int)
    mc = mc_maxc(tenths) + 2
    b, db, n = b_aki(tenths, mc)
    summary[f"mc_{name}"] = {"mc_maxc_plus_0.2": mc / 10, "b": round(b, 2), "b_err": round(db, 2), "n_above": n}

# Little America cluster
la = eq[(eq.latitude.between(41.54, 41.59)) & (eq.longitude.between(-109.91, -109.84)) & (eq.time >= "2024-01-01")].sort_values("time")
dt = la.time.diff().dt.total_seconds().dropna() / 86400
summary["little_america_cluster"] = {"n": len(la), "first": str(la.time.min()), "last": str(la.time.max()),
    "mag_median": float(la.mag.median()), "mag_max": float(la.mag.max()), "interevent_days_median": round(float(dt.median()), 1),
    "interevent_days_iqr": np.percentile(dt, [25, 75]).round(1).tolist(), "cv": round(float(dt.std() / dt.mean()), 2),
    "hours_utc": la.time.dt.hour.value_counts().sort_index().to_dict(), "depth_km_median": float(la.depth.median())}
summary["hour_utc_all_recent"] = rec.time.dt.hour.value_counts().sort_index().to_dict()
big = eq.sort_values("mag", ascending=False).head(8)
summary["largest"] = big[["time", "latitude", "longitude", "depth", "mag", "magType", "type", "id", "permit"]].astype(str).to_dict("records")
summary["permit_counts"] = eq.permit.replace("", "outside").value_counts().to_dict()
(OUT / "catalog_summary.json").write_text(json.dumps(summary, indent=1, default=str))
eq.to_csv(OUT / "comcat_events_classified.csv", index=False)
print(json.dumps(summary, indent=1, default=str))

fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
a = ax[0, 0]
for t, mk, col in (("earthquake", "o", "C0"), ("mine collapse", "*", "C3"), ("mining explosion", "s", "C2"), ("explosion", "x", "0.5")):
    s = c[c.type == t]
    a.scatter(s.time, s.mag, marker=mk, c=col, s=40 if mk == "*" else 14, label=f"{t} ({len(s)})")
a.axvline(DETAIL_START, color="k", ls=":", lw=0.8)
a.text(DETAIL_START, 1.3, " UU.GAWY\n installed", fontsize=7)
a.set(ylabel="ComCat magnitude", title="Events in the box by ComCat type")
a.legend(fontsize=7, loc="upper left")
a = ax[0, 1]
for name, sub, col in (("1981-2026", eq, "C0"), ("since 2018-08", rec, "C3")):
    m = np.sort(sub.mag.to_numpy())[::-1]
    a.semilogy(m, np.arange(1, len(m) + 1), ".", color=col, label=f"{name} (n={len(m)})")
    s = summary["mc_all" if name == "1981-2026" else "mc_since_2018_08"]
    a.axvline(s["mc_maxc_plus_0.2"], color=col, ls="--", lw=0.8)
    mm = np.linspace(s["mc_maxc_plus_0.2"], m.max(), 10)
    a.semilogy(mm, s["n_above"] * 10 ** (-s["b"] * (mm - s["mc_maxc_plus_0.2"])), color=col, lw=0.8,
               label=f"b={s['b']}±{s['b_err']}, Mc={s['mc_maxc_plus_0.2']:.1f}")
a.set(xlabel="magnitude", ylabel="N(≥M)", title="Magnitude–frequency (earthquakes and collapses)")
a.legend(fontsize=7)
a = ax[1, 0]
yr = eq.groupby(eq.time.dt.year).size().reindex(range(1981, 2027), fill_value=0)
a.bar(yr.index, yr.values, color="C0")
la_y = la.groupby(la.time.dt.year).size()
a.bar(la_y.index, la_y.values, color="C3", label="Little America cluster")
a.set(xlabel="year", ylabel="events per year", title="Annual rate")
a.legend(fontsize=7)
a = ax[1, 1]
a.hist(eq.depth, bins=np.arange(-4, 62, 1), color="C0", label="all")
a.hist(rec.depth, bins=np.arange(-4, 62, 1), color="C3", alpha=0.7, label="since 2018-08")
a.axvline(-1.5, color="k", ls="--", lw=0.8)
a.text(-1.3, a.get_ylim()[1] * 0.9, "trona level\n(≈ −1.5 km)", fontsize=7)
a.set(xlabel="ComCat depth (km below sea level)", ylabel="events", title="ComCat depths")
a.legend(fontsize=7)
fig.savefig(FIG / "catalog_summary.png", dpi=150)
