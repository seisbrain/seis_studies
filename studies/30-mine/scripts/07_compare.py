# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How far off the locations are, which way, on which side of the panel, and whether the stated errors
and the warnings say so.

Writes results/{accuracy,coverage,side,panel_alone,layers_alone,warnings,shifts}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from synthetic import RESAMPLES, accuracy, coverage, warned  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FAR = 100.0  # m, horizontally or in depth: an event that is off by more should have a warning
by = ["program", "network", "model", "truth", "setting", "group"]
events = pd.read_csv(STUDY / "results" / "events.csv").set_index("event")
t = pd.read_parquet(STUDY / "data" / "locations.parquet")

# The error over the stated one, by each program's own measure. Hypoinverse: ERH as a radius, and
# ERZ. NonLinLoc: its 68 % ellipse, and one standard deviation of the depth.
turn = np.radians(t.azimuth)
along = t.east_error * np.sin(turn) + t.north_error * np.cos(turn)
across = t.east_error * np.cos(turn) - t.north_error * np.sin(turn)
hypo = t.program == "hypoinverse"
t["epicentre_ratio"] = np.sqrt((along / t.major) ** 2 + (across / t.minor) ** 2).where(~hypo, t.horizontal_error / t.radius)
t["depth_ratio"] = t.depth_error.abs() / t.depth_stated
t["far"] = (t.horizontal_error > FAR) | (t.depth_error.abs() > FAR)
air = t.assign(above_ground=t.depth < 0).groupby(by, sort=False).above_ground.sum().reset_index()
accuracy(t, by).merge(air, on=by).round(2).to_csv(STUDY / "results" / "accuracy.csv", index=False)
shares = pd.concat([coverage(t, f"{what}_ratio", by).assign(what=what) for what in ("epicentre", "depth")])
stated = t.assign(horizontal_stated=t.radius.where(hypo, t.major)).groupby(by, sort=False)[["horizontal_stated", "depth_stated"]].median()
shares.merge(stated.reset_index(), on=by).round(4).to_csv(STUDY / "results" / "coverage.csv", index=False)
said = t.assign(wrong_unresolved=t.far & t.unresolved, right_unresolved=~t.far & t.unresolved)
said = said.groupby(by, sort=False)[["wrong_unresolved", "right_unresolved"]].sum().reset_index()
warned(t, "far", by).merge(said, on=by).to_csv(STUDY / "results" / "warnings.csv", index=False)

# The wrong side: events above the panel that are placed under its floor, and events below it placed
# above its roof. A place between roof and floor is neither.
level = np.select([t.depth < case.PANEL["roof"], t.depth > case.PANEL["floor"]], ["above", "below"], "level")
over = t[t.group.isin(["above", "below"]) & t.depth.notna()].assign(level=level[t.group.isin(["above", "below"]) & t.depth.notna()])
over["wrong"], over["level"] = (over.level != over.group) & (over.level != "level"), over.level == "level"
# ... and whether the stated error of a wrong one reaches back to the right side of the panel
back = np.where(over.group == "above", over.depth - case.PANEL["roof"], case.PANEL["floor"] - over.depth)
over["open"] = back < over.depth_stated
# ... and of all, whether the depth with its stated error reaches both over the roof and under the floor
over["spans"] = (over.depth - over.depth_stated < case.PANEL["roof"]) & (over.depth + over.depth_stated > case.PANEL["floor"])


def share(g):
    rng = np.random.default_rng(0)
    each = g.groupby("event").wrong.agg(["sum", "size"]).to_numpy()
    s = each[rng.integers(0, len(each), (RESAMPLES, len(each)))].sum(1)
    low, high = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return pd.Series(dict(located=len(g), wrong=g.wrong.sum(), wrong_share=g.wrong.mean(), low=low, high=high,
                          level_share=g.level.mean(), wrong_said_open=(g.wrong & g.open).sum(), spans_panel=g.spans.sum()))


over.groupby(by, sort=False)[over.columns.tolist()].apply(share).round(4).reset_index().to_csv(STUDY / "results" / "side.csv", index=False)

# The part of the panel alone: the same event and draw with it and without it
plain = t[t.setting == "plain"]
pair = plain.pivot(index=["program", "network", "model", "group", "event", "draw"], columns="truth",
                   values=["depth", "east_error", "north_error"])
moved = pd.DataFrame(dict(down=pair.depth.panel - pair.depth.solid, across=np.hypot(
    pair.east_error.panel - pair.east_error.solid, pair.north_error.panel - pair.north_error.solid)))
moved["largest_down"] = moved.down.abs()
alone = moved.groupby(["program", "network", "model", "group"], sort=False).agg(
    down_mean=("down", "mean"), down_median=("down", "median"), either_way_median=("largest_down", "median"),
    either_way_worst_tenth=("largest_down", lambda x: x.quantile(0.9)), either_way_largest=("largest_down", "max"),
    pairs=("down", "size"), changed=("largest_down", lambda x: (x > 0.01).sum()), across_median=("across", "median"),
    across_worst_tenth=("across", lambda x: x.quantile(0.9)))
alone.round(2).reset_index().to_csv(STUDY / "results" / "panel_alone.csv", index=False)

# The part of the layers alone: the same without the panel, with other layers and with the true ones
layers = plain[plain.truth == "solid"].pivot(index=["program", "network", "group", "event", "draw"], columns="model", values="depth")
layers = pd.concat([(layers[m] - layers.true).dropna().rename("down").reset_index().assign(model=m) for m in ("fast", "one")])
layers["either_way"] = layers.down.abs()
layers = layers.groupby(["program", "network", "model", "group"], sort=False).agg(down_median=("down", "median"), either_way_median=("either_way", "median"))
layers.round(2).reset_index().to_csv(STUDY / "results" / "layers_alone.csv", index=False)

# The mean shift of each event, for the figure
shift = t.groupby([*by, "event"], sort=False)[["east_error", "north_error", "depth_error"]].mean().reset_index()
shift.merge(events[["x", "y", "depth"]].reset_index(), on="event").round(1).to_csv(STUDY / "results" / "shifts.csv", index=False)
