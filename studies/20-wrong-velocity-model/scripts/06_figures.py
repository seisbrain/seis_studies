# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from the files in results/ and the structure of case.py.

    python -I scripts/06_figures.py            # from results/
    python -I scripts/06_figures.py --redraw   # from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
GROUP = {"under": "Under the network", "edge": "Near its edge", "shallow": "Shallower than 2 km", "outside": "Outside the network"}
MARK = {"under": "o", "edge": "s", "shallow": "v", "outside": "D"}
PROGRAM = {"hypoinverse": "Hypoinverse", "nonlinloc": "NonLinLoc"}
SHAPE = {"hypoinverse": "o", "nonlinloc": "D"}


def structure(data, theme):
    """The true model: a map at 1 km depth and a section from west to east, with the events."""
    t = THEMES[theme]
    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 9), layout="constrained", height_ratios=[2.6, 1])
    ink = "#1d2b36"  # on the colours of the map, in both themes
    limits = dict(vmin=data["map"].vp.min() / 1e3, vmax=data["section"].vp.max() / 1e3, cmap="viridis", shading="nearest")
    for ax, name, y in ((top, "map", "y"), (low, "section", "depth")):
        grid = data[name].pivot(index=y, columns="x", values="vp") / 1e3
        shown = ax.pcolormesh(grid.columns / 1e3, grid.index / 1e3, grid.to_numpy(), **limits)
    s, e = data["stations"], data["events"]
    top.plot(s.x / 1e3, s.y / 1e3, "^", ms=9, mfc="white", mec=ink, label="Station")
    low.plot(s.x / 1e3, -s.elevation / 1e3, "^", ms=7, mfc="white", mec=ink)
    for group, g in e.groupby("group", sort=False):
        for ax, y in ((top, g.y), (low, g.depth)):
            ax.plot(g.x / 1e3, y / 1e3, MARK[group], ms=6, mfc="#f08a5d", mec=ink, label=GROUP[group])
    top.set(ylabel="North (km)", aspect="equal", title="At 1 km depth", xlabel="East (km)")
    low.set(xlabel="East (km)", ylabel="Depth (km)", ylim=(16, -1.5), title="From west to east, through the middle")
    fig.colorbar(shown, ax=[top, low], label="P velocity (km/s)", shrink=0.6)
    fig.legend(*top.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    top.tick_params(colors=t["muted"], labelcolor=t["text"])
    return fig


def _rows(ax, labels, theme):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color=THEMES[theme]["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _beside(program):
    return {"hypoinverse": -0.16, "nonlinloc": 0.16}[program]


def accuracy(data, theme):
    """Median error (marker) and the worst tenth (end of the line) for each model and group."""
    groups, models = [g for g in GROUP if g in set(data.group)], list(dict.fromkeys(data.label))
    fig, axes = plt.subplots(len(groups), 2, figsize=(8, 2.7 * len(groups) + 0.6), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for row, group in zip(axes, groups):
        for ax, what, title in zip(row, ("horizontal", "depth"), ("horizontally", "in depth")):
            for program, g in data[data.group == group].groupby("program"):
                y = np.array([models.index(m) for m in g.label]) + _beside(program)
                a, b = g[f"{what}_median"] / 1e3, g[f"{what}_worst_tenth"] / 1e3
                ax.hlines(y, a, b, color=colour(program, theme), lw=2)
                ax.plot(a, y, SHAPE[program], color=colour(program, theme), ms=7, label=PROGRAM[program])
                ax.plot(b, y, "|", color=colour(program, theme), ms=9, mew=2)
            ax.set_title(f"{GROUP[group]}: {title}", loc="left")
            ax.set_xscale("log")
            _rows(ax, models, theme)
    ticks = [0.1, 0.3, 1, 3, 10, 30]
    low, high = ax.get_xlim()
    ax.set_xticks([v for v in ticks if low <= v <= high], [f"{v:g}" for v in ticks if low <= v <= high])
    ax.minorticks_off()
    for ax in axes[-1]:
        ax.set_xlabel("Error (km, logarithmic)")
    fig.legend(*_once(axes), loc="outside lower center", ncols=2, frameon=False)
    return fig


def _once(axes):
    found = {}
    for ax in np.ravel(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            found.setdefault(label, handle)
    return list(found.values()), list(found)


def coverage(data, theme):
    """The share of events whose truth is inside the stated error, against the 68 % it should be."""
    models = list(dict.fromkeys(data.label))
    settings = list(dict.fromkeys(data.setting))
    fig, axes = plt.subplots(len(settings), 2, figsize=(8, 2.6 * len(settings) + 0.6), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    names = {"default": "Defaults", "advised": "Advised settings", "delays": "Station delays"}
    for row, setting in zip(axes, settings):
        for ax, what, title in zip(row, ("epicentre", "depth"), ("epicentre", "depth")):
            ax.axvline(68, color=THEMES[theme]["muted"], ls="--", lw=1.2)
            for program, g in data[(data.setting == setting) & (data.what == what)].groupby("program"):
                y = np.array([models.index(m) for m in g.label]) + _beside(program)
                ax.hlines(y, 100 * g.low, 100 * g.high, color=colour(program, theme), lw=2)
                ax.plot(100 * g.share, y, SHAPE[program], color=colour(program, theme), ms=7, label=PROGRAM[program])
            ax.set_title(f"{names[setting]}: {title}", loc="left")
            ax.set_xlim(-3, 103)
            _rows(ax, models, theme)
    for ax in axes[-1]:
        ax.set_xlabel("Inside the stated error (%)")
    fig.legend(*_once(axes), loc="outside lower center", ncols=2, frameon=False)
    return fig


def shifts(data, theme):
    """Where each event goes with the mean model: from the truth to its mean location."""
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.6), layout="constrained", height_ratios=[1.5, 1], sharex="row", sharey="row")
    for column, (program, g) in zip(axes.T, data["events"].groupby("program")):
        ink = colour(program, theme)
        for ax, a, b, da, db in ((column[0], g.x, g.y, g.east_error, g.north_error),
                                 (column[1], g.x, g.depth, g.east_error, g.depth_error)):
            ax.quiver(a / 1e3, b / 1e3, da / 1e3, db / 1e3, angles="xy", scale_units="xy", scale=1, color=ink, width=0.007)
            ax.plot(a / 1e3, b / 1e3, ".", color=t["text"], ms=4)
        column[0].plot(data["stations"].x / 1e3, data["stations"].y / 1e3, "^", mfc="none", mec=t["muted"], ms=7)
        column[0].set(title=PROGRAM[program], aspect="equal", xlabel="East (km)", xlim=(-41, 41), ylim=(-41, 41))
        column[1].set(xlabel="East (km)", xlim=(-41, 41), ylim=(20, -2))
    axes[0, 0].set_ylabel("North (km)")
    axes[1, 0].set_ylabel("Depth (km)")
    return fig


FIGURES = {"structure": structure, "accuracy": accuracy, "coverage": coverage, "shifts": shifts}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

label = {k: v[0] for k, v in case.given_models().items()}
events, stations = pd.read_csv(RESULTS / "events.csv").query("use == 'judged'"), case.STATIONS.copy()
stations["elevation"] = case.elevation(stations.x, stations.y)
x = np.arange(-case.HALF_WIDTH, case.HALF_WIDTH + 1, 1000.0)
z = np.arange(-1000.0, 16001, 250.0)
px, py = np.meshgrid(x, x, indexing="ij")
sx, sz = np.meshgrid(x, z, indexing="ij")
flat = pd.DataFrame(dict(x=px.ravel(), y=py.ravel(), vp=case.true_velocity(np.stack([px, py, 0 * px + 1000], -1), "P").ravel()))
cut = pd.DataFrame(dict(x=sx.ravel(), depth=sz.ravel(), vp=case.true_velocity(np.stack([sx, 0 * sx, sz], -1), "P").ravel()))
save_figure("structure", structure, dict(map=flat.round(0), section=cut.round(0), stations=stations.round(0),
                                         events=events[["event", "group", "x", "y", "depth"]]))

a = pd.read_csv(RESULTS / "accuracy.csv")
a = a[(a.setting == "default") & (a.group != "network")]
save_figure("accuracy", accuracy, a.assign(label=a.model.map(label))[
    ["program", "model", "label", "group", "horizontal_median", "horizontal_worst_tenth", "depth_median", "depth_worst_tenth"]])
c = pd.read_csv(RESULTS / "coverage.csv")
c = c[c.group == "network"]
save_figure("coverage", coverage, c.assign(label=c.model.map(label))[
    ["program", "model", "label", "setting", "what", "stated", "share", "low", "high"]])
s = pd.read_csv(RESULTS / "shifts.csv").query("model == 'mean' and setting == 'default'")
save_figure("shifts", shifts, dict(events=s.merge(events[["event", "x", "y", "depth"]], on="event").drop(columns=["model", "setting"]),
                                   stations=stations[["station", "x", "y"]].round(0)))
