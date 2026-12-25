# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The tables: how near the models are, whether their errors say so, and what the locations gain.

Writes results/{accuracy,coverage,delays_alone,layers,velocities,starts,told,refit,mean_model,
true_delays,hypocentres,warnings}.csv. In the locations `network` is all groups of events but those outside the network.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
from synthetic import accuracy, coverage  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"

# --- The velocities, one row for each layer, wave and run -------------------------------------
m = pd.read_csv(RESULTS / "models.csv")
key = ["earth", "draw", "first", "run", "depth"]
v = pd.concat([m[key].assign(wave=w[1].upper(), found=m[w], true=m[f"true_{w}"], stated=m[f"{w}_uncertainty"],
                             resolution=m[f"{w}_resolution"]) for w in ("vp", "vs")], ignore_index=True)
v["off"] = 100 * (v.found / v.true - 1)
v["ratio"] = (v.found - v.true).abs() / v.stated.where(v.stated > 0)


def shares(g):
    ratio = g.ratio.dropna()
    return pd.Series(dict(velocities=len(g), median_off=g.off.abs().median(), worst_tenth_off=g.off.abs().quantile(0.9),
                          within_1=(ratio <= 1).mean(), within_2=(ratio <= 2).mean(), needed=ratio.quantile(0.68)))


by = ["earth", "first", "run"]
v.groupby(by, sort=False)[v.columns.tolist()].apply(shares).round(3).reset_index().to_csv(RESULTS / "velocities.csv", index=False)
v.groupby([*by, "wave", "depth"], sort=False).agg(
    true=("true", "first"), found=("found", "median"), lowest=("found", "min"), highest=("found", "max"),
    stated=("stated", "median"), off=("off", "median"), resolution=("resolution", "median")).round(3).reset_index().to_csv(
    RESULTS / "layers.csv", index=False)

# How far apart the first models end, in each draw and layer: the largest distance from the result
# of the good one, over the uncertainty stated there
d = v[v.run == "default"].pivot(index=["earth", "draw", "wave", "depth"], columns="first", values="found")
stated = v[(v.run == "default") & (v["first"] == "good")].set_index(["earth", "draw", "wave", "depth"]).stated
rows = [dict(earth=earth, first=name, median_apart=g.abs().median(), largest_apart=g.abs().max(),
             median_ratio=(g.abs() / stated.loc[g.index]).median(), largest_ratio=(g.abs() / stated.loc[g.index]).max(),
             within_stated=((g.abs() <= stated.loc[g.index]).mean()))
        for name in d if name != "good" for earth, g in (d[name] - d.good).groupby(level="earth", sort=False)]
pd.DataFrame(rows).round(3).to_csv(RESULTS / "starts.csv", index=False)

# What a user can do to learn how far off the model is, beside how far off it is (3D earth, good first
# model): the stated uncertainty, and half the distance between two halves of the events, drawn at random
# or by place, and between the runs with the tops 1 km higher and 1 km deeper. All in % of the velocity.
g = v[(v.earth == "3d") & (v["first"] == "good")]
g = g.assign(depth=case.TOPS[g.groupby(["draw", "run", "wave"]).cumcount()])  # the same layer, wherever its top was put
true = g[g.run == "default"].set_index(["draw", "wave", "depth"]).true
g = g.pivot(index=["draw", "wave", "depth"], columns="run", values=["found", "stated"])
told = pd.DataFrame({
    "error": (g.found["default"] - true).abs(), "stated": g.stated["default"],
    "random halves": (g.found["half 1"] - g.found["half 2"]).abs() / 2, "west and east": (g.found["west"] - g.found["east"]).abs() / 2,
    "other tops": (g.found["higher"] - g.found["deeper"]).abs() / 2}).div(true, axis=0) * 100
told.groupby(["wave", "depth"], sort=False).median().round(3).reset_index().to_csv(RESULTS / "told.csv", index=False)

# A second run without the picks that the first left more than case.WRONG_PICK off: how many of the
# velocities it moved by more than their stated error
c = v[v.run.isin(["default", "clean"])].pivot(index=["earth", "first", "draw", "wave", "depth"], columns="run", values=["found", "stated"])
moved = (c.found["clean"] - c.found["default"]).abs() > c.stated["default"]
moved.groupby(level=["earth", "first"]).agg(velocities="size", moved="sum").reset_index().to_csv(RESULTS / "refit.csv", index=False)

# Other ways to take the mean of the 3D earth: straight down under the stations, under those beside
# the basin (less than 1 km of sediments), and along the straight lines between events and stations
events = pd.read_csv(RESULTS / "events.csv")
taken = events[(events.use == "catalog") & (events.group != "outside")]
site = np.c_[case.STATIONS.x, case.STATIONS.y, -case.elevation(case.STATIONS.x, case.STATIONS.y)]
part = (np.arange(200)[:, None] + 0.5) / 200
rows = []
for w, mean in zip("PS", case.mean_by_depth()):
    under, along = [], np.zeros((2, len(case.TOPS)))
    for q in site:
        z = np.arange(q[2] + 5, case.DEEPEST, 10.0)
        s = 1 / case.true_velocity(np.stack([0 * z + q[0], 0 * z + q[1], z], -1), w)
        layer = np.searchsorted(case.TOPS[1:], z)
        under.append(np.bincount(layer, s) / np.bincount(layer))
        for e in taken[["x", "y", "depth"]].to_numpy():
            p = q + (e - q) * part
            layer, step = np.searchsorted(case.TOPS[1:], p[:, 2]), np.linalg.norm(e - q) / len(part)
            along += step * np.stack([np.bincount(layer, x, len(case.TOPS)) for x in (1 / case.true_velocity(p, w), 0 * p[:, 0] + 1)])
    beside = case.basin(site[:, 0], site[:, 1]) < 1000
    rows.append(pd.DataFrame(dict(wave=w, depth=case.TOPS, area=mean, under_stations=1 / np.mean(under, 0),
                                  beside_basin=1 / np.mean(np.array(under)[beside], 0), along_rays=along[1] / along[0])))
means = pd.concat(rows)
for other in ("under_stations", "beside_basin", "along_rays"):
    means[f"{other}_off"] = 100 * (means[other] / means.area - 1)
means.round(2).to_csv(RESULTS / "mean_model.csv", index=False)

# --- The station delays, against what the 3D earth does to the times ---------------------------
# The earth of layers is the mean of the 3D one, so the true delay of a station is how much later the
# waves of the events taken arrive in the 3D earth than in the layers, less the mean of P over the stations
w = pd.read_csv(RESULTS / "travel_times.csv").merge(events[(events.use == "catalog") & (events.group != "outside")][["event"]], on="event")
w = w.pivot(index=["event", "station", "phase"], columns="earth", values="travel_time")
true = (w["3d"] - w["layers"]).groupby(["station", "phase"]).mean()
true -= true.xs("P", level="phase").mean()
q = pd.read_csv(RESULTS / "delays.csv").query("run == 'default'").rename(columns={"p_delay": "P", "s_delay": "S"})
q = q.melt(["earth", "draw", "first", "station"], ["P", "S"], "phase", "found")
q["true"] = np.where(q.earth == "3d", true.reindex(pd.MultiIndex.from_frame(q[["station", "phase"]])).to_numpy(), 0.0)
q.groupby(["earth", "first", "station", "phase"], sort=False).agg(true=("true", "first"), found=("found", "median"), scatter=("found", "std")).round(4).reset_index().to_csv(
    RESULTS / "true_delays.csv", index=False)

# --- The events that went into the models -----------------------------------------------------
p = pd.read_parquet(STUDY / "data" / "hypocentres.parquet")
p["depth_ratio"] = p.depth_error.abs() / p.depth_stated
p["horizontal_ratio"] = p.horizontal_error / p.major
p.groupby(["earth", "first", "when"], sort=False).agg(
    events=("event", "size"), horizontal_median=("horizontal_error", "median"), depth_median=("depth_error", lambda x: x.abs().median()),
    depth_within_1=("depth_ratio", lambda x: (x <= 1).mean()), depth_within_2=("depth_ratio", lambda x: (x <= 2).mean()),
    depth_stated=("depth_stated", "median")).round(3).reset_index().to_csv(RESULTS / "hypocentres.csv", index=False)

# --- The warnings of the inversion ------------------------------------------------------------
r = pd.read_csv(RESULTS / "runs.csv").fillna({"warnings": ""})
r.groupby(by, sort=False).agg(
    runs=("draw", "size"), warned=("warnings", lambda x: x.ne("").sum()), poor_fit=("warnings", lambda x: x.str.contains("PoorFit").sum()),
    converged=("converged", "sum"), events=("events", "median"), picks=("picks", "median"),
    p_unexplained=("p_unexplained", "median"), s_unexplained=("s_unexplained", "median")).round(3).reset_index().to_csv(
    RESULTS / "warnings.csv", index=False)

# --- The events that were only located --------------------------------------------------------
t = running.error_ratios(pd.read_parquet(RESULTS / "locations.parquet"))
t = pd.concat([t, t[t.group != "outside"].assign(group="network")])
by = ["earth", "program", "first", "with", "group"]
accuracy(t, by).round(3).to_csv(RESULTS / "accuracy.csv", index=False)

# What the delays do on their own: the median errors (m) of each draw with the inverted model alone,
# and with its delays
a = t[(t.earth == "3d") & t["with"].isin(["inverted", "inverted+delays"]) & t.group.isin(["network", "outside"])]
a = a.assign(epicentre=a.horizontal_error, depth=a.depth_error.abs(), way=a["with"].map({"inverted": "alone", "inverted+delays": "with_delays"}))
a = a.groupby(["group", "program", "first", "draw", "way"])[["epicentre", "depth"]].median().unstack("way")
a.columns = ["_".join(c) for c in a.columns]
a.round(1).reset_index().to_csv(RESULTS / "delays_alone.csv", index=False)
pd.concat([coverage(t[t.group.isin(["network", "outside"])], f"{what}_ratio", by).assign(what=what) for what in ("epicentre", "depth")]).round(4).to_csv(
    RESULTS / "coverage.csv", index=False)
