# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from results/. `--redraw` draws them again from fig/*.csv."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import OUT, PLACE, RADIUS  # noqa: E402
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

NAMES = {"groups": "seis, groups of similar events", "single": "seis, defaults: each event a template",
         "single 100 close": "and 100 false alarms a day, within 0.5 s", "authors": "the authors' way"}


def looks(theme):
    """Colour, marker, line and filling of each way."""
    seis, theirs, open_ = colour("seis", theme), colour("scipy", theme), THEMES[theme]["surface"]
    return {"groups": (seis, "o", ":", seis), "single": (seis, "D", "--", open_), "single 100 close": (seis, "D", "-", seis),
            "authors": (theirs, "s", "-", theirs)}


def plain(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def stations(data, theme):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(6.4, 6.0), layout="constrained")
    round_ = np.linspace(0, 2 * np.pi, 100)
    ax.plot(RADIUS / 1000 * np.cos(round_), RADIUS / 1000 * np.sin(round_), color=t["muted"], lw=1, ls=":")
    ax.text(11.5, -11.5, "events counted\nwithin 15 km", color=t["muted"], ha="left", va="top")
    ax.plot(0, 0, "*", ms=17, color=t["text"], mec=t["surface"])
    ax.annotate("magnitude 5.2", (0, 0), (-8, -14), textcoords="offset points", ha="right")
    x = (data.longitude - PLACE[1]) * 111.2 * np.cos(np.radians(PLACE[0]))
    y = (data.latitude - PLACE[0]) * 111.2
    yn = data.station.str.startswith("YN")
    for on, name, style in (
        (data.use == "detection", "detection", dict(marker="^", ms=10, color=colour("seis", theme), mec=t["surface"])),
        ((data.use == "check") & yn, "check: temporary network", dict(marker="v", ms=10, color=colour("scipy", theme), mec=t["surface"])),
        ((data.use == "check") & ~yn, "check: kept out", dict(marker="^", ms=9, mfc=t["surface"], color=t["muted"], mew=1.6)),
    ):
        ax.plot(x[on], y[on], ls="none", label=name, **style)
    beside = {"TR02": (9, -4, "left"), "TR04": (9, -8, "left"), "DNR": (-9, -4, "right"), "SND": (9, -4, "left")}
    for name, a, b in zip(data.station, x, y, strict=True):
        right, up, side = beside.get(name.split(".")[1], (0, 8, "center"))
        ax.annotate(name.split(".")[1], (a, b), (right, up), textcoords="offset points", ha=side)
    ax.set_aspect("equal")
    ax.set(xlabel="east (km)", ylabel="north (km)", ylim=(-26, 28), xlim=(-26, 25))
    ax.legend(loc="lower left", frameon=False)
    plain(ax)
    return fig


def curve(d, theme):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    ax.axvline(1, ymax=0.72, color=t["muted"], lw=1, ls=":")
    ax.text(1.04, 72, "compared here", color=t["muted"], ha="left", va="top")
    for way, (c, mark, line, fill) in looks(theme).items():
        x = d[d.way == way]
        ax.plot(x.false_percent, x.found_percent, line, marker=mark, ms=8, lw=2, color=c, mfc=fill, mec=c, label=NAMES[way])
        for row in x.itertuples():
            if way in ("groups", "single 100 close") and row.level <= 5:
                ax.annotate(f"{row.level:g}" + (" stations" if row.level == 3 else ""), (row.false_percent, row.found_percent),
                            (6, -16), textcoords="offset points", ha="left", color=t["muted"])
            if way == "authors" and row.level in (9.5, 12, 14, 16):
                ax.annotate(f"{row.level:g}" + (" deviations" if row.level == 12 else ""), (row.false_percent, row.found_percent),
                            (0, 9), textcoords="offset points", ha="center", color=t["muted"])
    ax.set_xscale("symlog", linthresh=1, linscale=0.7)
    ax.set_xticks([0, 0.5, 1, 5, 10, 20, 50], ["0", "0.5", "1", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set(xlabel="events that are false, at most (%)", ylabel="published new events found (%)", ylim=(0, 100), xlim=(-0.05, 75))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    plain(ax)
    return fig


def time(d, theme):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    steps = d.drop_duplicates("from_h")
    names = ["0–15 min", "15–60 min", *(f"{a:g}–{b:g} h" for a, b in zip(steps.from_h[2:], steps.to_h[2:], strict=True))]
    for way, (c, mark, line, fill) in looks(theme).items():
        x = d[d.way == way]
        ax.plot(range(len(x)), x.found_percent, line, marker=mark, ms=8, lw=2, color=c, mfc=fill, mec=c, label=NAMES[way])
    ax.set_xticks(range(len(names)), [f"{n}\n{k}" for n, k in zip(names, steps.published, strict=True)])
    ax.set(xlabel="time after the mainshock, and below it the number of published new events", ylabel="found (%)", ylim=(0, 100))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncols=2)
    plain(ax)
    return fig


def tables():
    found, by_time = pd.read_csv(OUT / "found.csv"), pd.read_csv(OUT / "by_time.csv")
    found = found[(found["list"] == 12) & (found.events > 0) & found.way.isin(NAMES) & (found.false_share < 0.7)]
    return {"stations": pd.read_csv(OUT / "stations.csv")[["station", "use", "latitude", "longitude"]],
            "curve": found.assign(false_percent=(100 * found.false_share).round(2), found_percent=(100 * found.share_beyond_chance).round(2))[
                ["way", "level", "events", "false_percent", "found_percent"]],
            "time": by_time[by_time.way.isin(NAMES)].assign(found_percent=(100 * by_time.share_beyond_chance).round(1))[
                ["way", "from_h", "to_h", "published", "found_percent"]]}


DRAW = {"stations": stations, "curve": curve, "time": time}
if "--redraw" in sys.argv:
    for name, draw in DRAW.items():
        draw_figure(name, draw)
else:
    for name, data in tables().items():
        save_figure(name, DRAW[name], data)
