# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The relocations against the truth, once the shift of the cluster as a whole is taken off.

Writes results/faults.csv (the distance between the faults, the events nearer to their own, those
lost, the shift; over the draws), accuracy.csv (relative errors) and coverage.csv (how often the
truth is inside the stated error), and results/relative.parquet (not committed) for the figures.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import measures  # noqa: E402
from synthetic import accuracy, coverage  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
BY = ["case", "model", "data", "program"]
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
table = measures.relative(pd.read_parquet(STUDY / "results" / "relocations.parquet"), events)
table.to_parquet(STUDY / "results" / "relative.parquet")

runs = measures.faults(table)
found = runs.groupby(BY, sort=False).agg(
    true_distance=("true_distance", "first"), distance=("distance", "median"), distance_least=("distance", "min"),
    distance_most=("distance", "max"), own_fault=("own_fault", "mean"), own_fault_least=("own_fault", "min"),
    own_fault_most=("own_fault", "max"), events=("events", "sum"), lost=("lost", "sum"), other_clusters=("other_clusters", "sum"),
    shift_horizontal=("shift_horizontal", "median"), shift_depth=("shift_depth", "median")).reset_index()
found.round(4).to_csv(STUDY / "results" / "faults.csv", index=False)

accuracy(table, BY)[BY + ["events", "located", "horizontal_median", "horizontal_worst_tenth", "depth_median", "depth_worst_tenth"]].round(
    1).to_csv(STUDY / "results" / "accuracy.csv", index=False)

# What is stated, relative to the cluster: HypoDD's errors hold 95 %, the horizontal ones as an
# ellipse whose longer half-axis is given; GrowClust's depth error is a median deviation, 50 %,
# and its horizontal one has no level.
stated = table[(table.model == "mean") & (table.program != "hypoinverse") & table.relocated]
parts = [stated.assign(what="depth", ratio=stated.depth_error.abs() / stated.depth_uncertainty)]
ellipse = stated[stated.program == "hypodd"]
parts.append(ellipse.assign(what="epicentre", ratio=ellipse.horizontal_error / ellipse.horizontal_uncertainty))
shares = coverage(pd.concat(parts), "ratio", ["case", "data", "program", "what"])
shares["promised"] = shares.program.map({"hypodd": 0.95, "growclust": 0.5})
shares.drop(columns="needed").round(4).to_csv(STUDY / "results" / "coverage.csv", index=False)
print(found.round(2).to_string(), shares.round(2).to_string(), sep="\n")
