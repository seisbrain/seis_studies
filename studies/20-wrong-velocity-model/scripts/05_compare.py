# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The tables: how far off, which way, whether the stated errors and the warnings say so.

Writes results/{accuracy,coverage,warnings,above_ground,shifts}.csv. The events outside the network have rows of
their own; `network` is all others together.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from synthetic import accuracy, coverage, warned  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FAR = 5000.0  # m, horizontally or in depth: an event that is off by more should have a warning
by = ["program", "model", "setting", "group"]

t = pd.read_parquet(STUDY / "results" / "locations.parquet")

# The error divided by the stated one, by each program's own measure. Hypoinverse: ERH as a
# radius, and ERZ.
# NonLinLoc: its 68 % ellipse, and one standard deviation of depth.
turn = np.radians(t.azimuth)
along = t.east_error * np.sin(turn) + t.north_error * np.cos(turn)
across = t.east_error * np.cos(turn) - t.north_error * np.sin(turn)
ellipse = np.sqrt((along / t.major) ** 2 + (across / t.minor) ** 2)
hypo = t.program == "hypoinverse"
t["epicentre_ratio"] = ellipse.where(~hypo, t.horizontal_error / t.radius)
t["depth_ratio"] = t.depth_error.abs() / t.depth_stated
t["far"] = (t.horizontal_error > FAR) | (t.depth_error.abs() > FAR)

t = pd.concat([t, t[t.group != "outside"].assign(group="network")])
accuracy(t, by).round(3).to_csv(STUDY / "results" / "accuracy.csv", index=False)
shares = pd.concat([coverage(t, f"{what}_ratio", by).assign(what=what) for what in ("epicentre", "depth")])
stated = t.assign(horizontal_stated=t.radius.where(hypo, t.major)).groupby(by, sort=False)[["horizontal_stated", "depth_stated"]].median()
shares.merge(stated.reset_index(), on=by).round(4).to_csv(STUDY / "results" / "coverage.csv", index=False)
warned(t, "far", by).to_csv(STUDY / "results" / "warnings.csv", index=False)

# Events placed in the air: a wrong model can fit best there
x, y = case.to_xy(t.latitude, t.longitude)
t["above_ground"] = -t.depth > case.elevation(x, y)
t.groupby(by, sort=False).above_ground.agg(["size", "sum"]).reset_index().to_csv(
    STUDY / "results" / "above_ground.csv", index=False)

# The mean shift of each event, for the map
shift = t[t.group != "network"].groupby(["program", "model", "setting", "group", "event"], sort=False)[
    ["east_error", "north_error", "depth_error"]].mean()
shift.round(1).reset_index().to_csv(STUDY / "results" / "shifts.csv", index=False)
