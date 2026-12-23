# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare curves and profiles with the truth.

Writes results/curve_accuracy.csv, profile_accuracy.csv, vs30.csv, searches.csv, signs.csv and
vp_rule.csv. Errors are in % of the true velocity; the ranges are those of other draws of the
noise (synthetic.coverage).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import synthetic  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
WRONG = 20.0  # %: a profile is called wrong if the median error of its layers is larger


def summary(table, by):
    """Median error, worst tenth, bias, the median stated error, and the share inside it."""
    table = table.assign(ratio=(table.velocity - table.true).abs() / table.uncertainty, event=table.draw)
    off = 100 * (table.velocity / table.true - 1)
    table = table.assign(off=off, size=off.abs(), stated_error=100 * table.uncertainty / table.velocity)
    out = table.groupby(by, sort=False).agg(
        velocities=("off", "size"), draws=("draw", "nunique"), median=("size", "median"),
        worst_tenth=("size", lambda x: x.quantile(0.9)), bias=("off", "mean"), median_stated=("stated_error", "median")).reset_index()
    inside = synthetic.coverage(table, "ratio", by).drop(columns="stated")
    return out.merge(inside, on=by).round(3)


measured = pd.read_csv(RESULTS / "measured.csv")
curves = pd.read_csv(RESULTS / "curves.csv")
by = ["site", "kind", "what", "minutes", "velocity_type"]
accuracy = summary(curves, by)
tried = measured.groupby(by[:-1], sort=False).agg(tried=("draw", "size"), found=("velocities", lambda n: int((n > 0).sum()))).reset_index()
waves = curves.assign(wave=curves.velocity * curves.period).groupby(by[:-1]).wave.quantile([0.01, 0.99]).unstack().set_axis(
    ["shortest_wave", "longest_wave"], axis=1).round(1).reset_index()
accuracy = tried.merge(waves, how="left").merge(accuracy, on=by[:-1], how="left")
accuracy.to_csv(RESULTS / "curve_accuracy.csv", index=False)

runs = pd.read_csv(RESULTS / "runs.csv")
key = ["site", "way", "draw", "start", "setting"]
layers = pd.read_csv(RESULTS / "profiles.csv").rename(columns=dict(vs="velocity", vs_uncertainty="uncertainty")).merge(
    runs[[*key, "longest_wave"]], on=key)
middle = (layers.top + layers.bottom) / 2 / layers.longest_wave
part = pd.cut(middle, [0, 1 / 8, 1 / 4, 1 / 2], labels=["to 1/8", "1/8 to 1/4", "1/4 to 1/2"]).astype(str)
layers = pd.concat([layers.assign(depth="all"), layers.assign(depth=part)])
summary(layers, ["site", "way", "setting", "start", "depth"]).to_csv(RESULTS / "profile_accuracy.csv", index=False)

off = 100 * (runs.vs30 / runs.true_vs30 - 1)
runs.assign(off=off, size=off.abs()).groupby(["site", "way", "setting", "start"], sort=False).agg(
    runs=("off", "size"), true=("true_vs30", "first"), median=("vs30", "median"), off=("off", "median"), largest=("size", "max"),
).round(1).reset_index().to_csv(RESULTS / "vs30.csv", index=False)

# where the search for the best model stopped before it had it
runs.assign(stopped=~runs.converged).groupby(["site", "way", "setting", "start"], sort=False).agg(
    runs=("stopped", "size"), stopped=("stopped", "sum"), misfit=("misfit", "median"), largest_misfit=("misfit", "max"),
).round(2).reset_index().to_csv(RESULTS / "searches.csv", index=False)

# how far the rule for the P velocities moves the S velocities
rule = layers[layers.depth == "all"].pivot(index=["site", "way", "start", "draw", "layer"], columns="setting", values="velocity").dropna(subset=["default", "vp known"])
moved = 100 * (rule["default"] / rule["vp known"] - 1).abs()
moved.groupby(level=["site", "way", "start"], sort=False).agg(["median", "max"]).round(2).reset_index().to_csv(RESULTS / "vp_rule.csv", index=False)

# do the signs that the guide names tell a wrong profile: a warning, and two starts that disagree?
error = layers[layers.depth == "all"].assign(size=lambda t: 100 * (t.velocity / t.true - 1).abs()).groupby(key)["size"].median()
pair = layers[layers.depth == "all"].pivot(index=["site", "way", "draw", "setting", "layer"], columns="start", values=["velocity", "uncertainty"])
apart = (pair["velocity", "third"] - pair["velocity", "line"]).abs() > np.hypot(pair["uncertainty", "third"], pair["uncertainty", "line"])
apart = apart.groupby(level=["site", "way", "draw", "setting"]).any()
runs = runs.fillna({"warnings": ""}).merge(error.rename("horizontal_error").reset_index(), on=key)
runs["wrong"] = runs.horizontal_error > WRONG
for sign, said in (("a warning", runs.warnings), ("two starts disagree", runs.set_index(key[:3] + ["setting"]).index.map(apart).map({True: "yes", False: ""}))):
    runs[sign] = np.asarray(said)
runs["either"] = runs["a warning"] + runs["two starts disagree"]
signs = [synthetic.warned(runs.assign(warnings=runs[s]), "wrong", ["site", "way", "setting"]).assign(sign=s)
         for s in ("a warning", "two starts disagree", "either")]
pd.concat(signs).to_csv(RESULTS / "signs.csv", index=False)
