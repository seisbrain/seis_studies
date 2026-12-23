# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The tables: how far off, which way, whether the stated errors and the warnings say so.

Writes results/{accuracy,coverage,warnings}.csv. The events outside the network have rows of
their own; `network` is all others together.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from synthetic import accuracy, coverage, warned  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FAR = 5000.0  # m, horizontally or in depth: an event that is off by more should have a warning
by = ["program", "model", "setting", "group"]

t = pd.read_parquet(STUDY / "results" / "locations.parquet")

# Inside the stated error, by each program's own measure. Hypoinverse: a circle of radius ERH and
# ERZ. NonLinLoc: its 68 % ellipse, and one standard deviation of depth.
turn = np.radians(t.azimuth)
along = t.east_error * np.sin(turn) + t.north_error * np.cos(turn)
across = t.east_error * np.cos(turn) - t.north_error * np.sin(turn)
ellipse = (along / t.major) ** 2 + (across / t.minor) ** 2 <= 1
circle = t.horizontal_error <= t.radius
hypo = t.program == "hypoinverse"
t["epicentre_inside"] = ellipse.where(~hypo, circle).astype(object).where(np.where(hypo, t.radius, t.major) > 0, None)
t["depth_inside"] = (t.depth_error.abs() <= t.depth_stated).astype(object).where(t.depth_stated.notna(), None)
t["far"] = (t.horizontal_error > FAR) | (t.depth_error.abs() > FAR)

t = pd.concat([t, t[t.group != "outside"].assign(group="network")])
accuracy(t, by).round(3).to_csv(STUDY / "results" / "accuracy.csv", index=False)
shares = pd.concat([coverage(t, f"{what}_inside", by).assign(what=what) for what in ("epicentre", "depth")])
stated = t.assign(horizontal_stated=t.radius.where(hypo, t.major)).groupby(by, sort=False)[["horizontal_stated", "depth_stated"]].median()
shares.merge(stated.reset_index(), on=by).round(4).to_csv(STUDY / "results" / "coverage.csv", index=False)
warned(t, "far", by).to_csv(STUDY / "results" / "warnings.csv", index=False)

# The mean shift of each event, for the map
shift = t[t.group != "network"].groupby(["program", "model", "setting", "group", "event"], sort=False)[
    ["east_error", "north_error", "depth_error"]].mean()
shift.round(1).reset_index().to_csv(STUDY / "results" / "shifts.csv", index=False)
