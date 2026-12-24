# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from the files in results/ and the structure of case.py.

    python -I scripts/07_figures.py            # from results/
    python -I scripts/07_figures.py --redraw   # from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from figures import THEMES, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
FIRST = {name: label for name, (label, *_) in case.first_models().items()}
#: Colours and markers of the first models, and of what the events are located with.
INK = {"light": ["#0f84a6", "#ce54a7", "#b08e15", "#5847b7"], "dark": ["#32a0c5", "#cf71bd", "#bc990c", "#8f86ec"]}
SHAPE = ["o", "s", "D", "v"]
WITH = {"first": "First model", "first+delays": "First model, delays", "inverted": "Inverted", "inverted+delays": "Inverted, delays"}
PROGRAM = {"hypoinverse": "Hypoinverse", "nonlinloc": "NonLinLoc"}


def structure(data, theme):
    """The true 3D earth: a map at 1 km depth and a section, with the events of both sets."""
    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 9), layout="constrained", height_ratios=[2.6, 1])
    ink = "#1d2b36"  # on the colours of the map, in both themes
    limits = dict(vmin=data["map"].vp.min() / 1e3, vmax=data["section"].vp.max() / 1e3, cmap="viridis", shading="nearest")
    for ax, name, y in ((top, "map", "y"), (low, "section", "depth")):
        grid = data[name].pivot(index=y, columns="x", values="vp") / 1e3
        shown = ax.pcolormesh(grid.columns / 1e3, grid.index / 1e3, grid.to_numpy(), **limits)
    s, e = data["stations"], data["events"]
    top.plot(s.x / 1e3, s.y / 1e3, "^", ms=9, mfc="white", mec=ink, label="Station")
    low.plot(s.x / 1e3, -s.elevation / 1e3, "^", ms=7, mfc="white", mec=ink)
    for use, mark, fill, label in (("catalog", ".", "white", "For the model"), ("judged", "o", "#f08a5d", "Only located")):
        g = e[e.use == use]
        for ax, y in ((top, g.y), (low, g.depth)):
            ax.plot(g.x / 1e3, y / 1e3, mark, ms=6, mfc=fill, mec=ink, mew=0.8, label=label)
    top.set(ylabel="North (km)", aspect="equal", title="At 1 km depth", xlabel="East (km)")
    low.set(xlabel="East (km)", ylabel="Depth (km)", ylim=(16, -1.5), title="From west to east, through the middle")
    fig.colorbar(shown, ax=[top, low], label="P velocity (km/s)", shrink=0.6)
    fig.legend(*top.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def velocities(data, theme):
    """How far each layer is off the true mean: first models (open) and inverted ones (filled)."""
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), layout="constrained", sharex=True, sharey=True)
    depths = sorted(data.depth.unique())
    edges = [f"{d / 1e3:g}".replace("-", "−") for d in depths]
    labels = [f"{a} to {b} km" for a, b in zip(edges, edges[1:])] + [f"below {edges[-1]} km"]
    for row, earth, title in zip(axes, ("layers", "3d"), ("Earth of layers", "3D earth")):
        for ax, wave in zip(row, "PS"):
            ax.axvline(0, color=t["muted"], lw=1.2)
            for i, (name, label) in enumerate(FIRST.items()):
                g = data[(data.earth == earth) & (data.wave == wave) & (data["first"] == name)]
                y = np.array([depths.index(d) for d in g.depth]) + 0.18 * (i - 1.5)
                ink = INK[theme][i]
                ax.hlines(y, g.low, g.high, color=ink, lw=2)
                ax.plot(g.start, y, SHAPE[i], mfc="none", mec=ink, ms=6, alpha=0.8)
                ax.plot(g.off, y, SHAPE[i], color=ink, ms=6, label=label)
            ax.set_title(f"{title}: {wave} velocity", loc="left")
            ax.set_yticks(range(len(depths)), labels)
            ax.set_ylim(len(depths) - 0.5, -0.5)
            ax.grid(axis="x", color=t["grid"])
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Off the true mean velocity (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig


def locations(data, theme):
    """The median errors of the events that were only located, for each first model."""
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained", sharex=True, sharey=True)
    for row, program in zip(axes, PROGRAM):
        for ax, what, title in zip(row, ("horizontal", "depth"), ("epicentre", "depth")):
            of = data[data.program == program]
            for name, dash, label in (("mean", "--", "True mean model"), ("3d", ":", "True 3D earth")):
                g = of[of["with"] == name]
                if len(g):
                    ax.axvline(g[f"{what}_median"].iloc[0] / 1e3, color=t["muted"], ls=dash, lw=1.4, label=label)
            for i, (name, label) in enumerate(WITH.items()):
                g = of[of["with"] == name].set_index("first").loc[list(FIRST)]
                y = np.arange(len(FIRST)) + 0.19 * (i - 1.5)
                ax.hlines(y, g[f"{what}_median"] / 1e3, g[f"{what}_worst_tenth"] / 1e3, color=INK[theme][i], lw=2)
                ax.plot(g[f"{what}_median"] / 1e3, y, SHAPE[i], color=INK[theme][i], ms=7, label=label)
            ax.set_title(f"{PROGRAM[program]}: {title}", loc="left")
            ax.set_yticks(range(len(FIRST)), list(FIRST.values()))
            ax.set_ylim(len(FIRST) - 0.5, -0.5)
            ax.grid(axis="x", color=t["grid"])
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    axes[0, 0].set_xlim(0, 1.03 * data[["horizontal_worst_tenth", "depth_worst_tenth"]].max(axis=None) / 1e3)  # of all four
    for ax in axes[-1]:
        ax.set_xlabel("Error (km)")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


FIGURES = {"structure": structure, "velocities": velocities, "locations": locations}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

events, stations = pd.read_csv(RESULTS / "events.csv"), case.STATIONS.copy()
stations["elevation"] = case.elevation(stations.x, stations.y)
x = np.arange(-case.HALF_WIDTH, case.HALF_WIDTH + 1, 1000.0)
z = np.arange(-1000.0, 16001, 250.0)
px, py = np.meshgrid(x, x, indexing="ij")
sx, sz = np.meshgrid(x, z, indexing="ij")
flat = pd.DataFrame(dict(x=px.ravel(), y=py.ravel(), vp=case.true_velocity(np.stack([px, py, 0 * px + 1000], -1), "P").ravel()))
cut = pd.DataFrame(dict(x=sx.ravel(), depth=sz.ravel(), vp=case.true_velocity(np.stack([sx, 0 * sx, sz], -1), "P").ravel()))
save_figure("structure", structure, dict(map=flat.round(0), section=cut.round(0), stations=stations.round(0),
                                         events=events[["event", "use", "x", "y", "depth"]]))

v = pd.read_csv(RESULTS / "layers.csv").query("run == 'default'")
given = pd.read_csv(RESULTS / "given_models.csv").rename(columns={"model": "first"}).melt(["first", "depth"], ["vp", "vs"], "wave", "start")
v = v.merge(given.assign(wave=given.wave.str[1].str.upper()), on=["first", "depth", "wave"])
for column, of in (("off", "found"), ("low", "lowest"), ("high", "highest"), ("start", "start")):
    v[column] = 100 * (v[of] / v.true - 1)
save_figure("velocities", velocities, v[["earth", "first", "wave", "depth", "start", "off", "low", "high"]].round(2))

a = pd.read_csv(RESULTS / "accuracy.csv").query("earth == '3d' and group == 'network'")
save_figure("locations", locations, a[["program", "first", "with", "horizontal_median", "horizontal_worst_tenth",
                                       "depth_median", "depth_worst_tenth"]])
