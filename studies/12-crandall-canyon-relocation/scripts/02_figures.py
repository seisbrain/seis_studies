# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both site themes from the saved plot tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]


def delays(fig, c):
    data = pd.read_csv(STUDY / "fig" / "delays.csv")
    ax = fig.axes[0]
    for phase, marker, color in [("P", "o", c["seis"]), ("S", "^", c["muted"])]:
        g = data[data.phase == phase]
        ax.scatter(g.lag, g.cc, marker=marker, color=color, s=29, alpha=.72, label=phase)
    ax.axhline(data.threshold.iloc[0], color=c["reference"], ls="--", lw=1.3)
    ax.set(xlabel="Lag subtracted from catalog difference (s)", ylabel="Peak correlation")
    ax.set_axisbelow(True)
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)


def clusters(fig, c):
    data = pd.read_csv(STUDY / "fig" / "clusters.csv")
    ids = list(data.event.unique())
    for ax, mode in zip(fig.axes, ["catalog", "combined"]):
        for name, marker, offset in [("GrowClust", "o", -.19), ("HypoDD", "s", .19)]:
            g = data[(data.program == name) & (data["mode"] == mode)]
            y = np.array([ids.index(i) for i in g.event]) + offset
            ax.scatter(g.members, y, marker=marker, s=40, color=c[name.lower()], label=name)
        ax.set(yticks=range(len(ids)), yticklabels=ids, xticks=range(len(ids)+1),
               xlim=(-.35, len(ids)+.35), title="Catalog only" if mode=="catalog" else "With correlations")
        ax.set_axisbelow(True)
        ax.invert_yaxis()
    fig.axes[0].legend(loc="upper right")
    fig.axes[-1].set_xlabel("Relocated cluster size (0 = skipped)")


plotstyle.save("delays", delays, STUDY / "fig", figsize=(5.3, 3.9))
plotstyle.save("clusters", clusters, STUDY / "fig", figsize=(5.2, 6.4), nrows=2, sharex=True)


def offsets(fig, c):
    data = pd.read_csv(STUDY / "fig" / "offsets.csv")
    ids = sorted(data.event.unique())
    limit = data.limit.iloc[0]
    for ax, program in zip(fig.axes, ["GrowClust", "HypoDD"]):
        g = data[data.program == program]
        ax.axvspan(-limit, limit, color=c["fill"])
        ax.axvline(0, color=c["reference"], lw=1, ls="--")
        for mode, marker, label in [("catalog", "o", "Catalog only"),
                                    ("combined", "x", "With correlations")]:
            subset = g[g["mode"] == mode]
            y = [ids.index(i) for i in subset.event]
            style = (dict(edgecolors=c[program.lower()], facecolors="none", s=95)
                     if mode == "catalog" else dict(color=c[program.lower()], s=52))
            ax.scatter(subset.relative_depth, y, marker=marker, label=label, lw=1.6, **style)
        ax.set(yticks=range(len(ids)), yticklabels=ids, title=program)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        ax.margins(x=.08, y=.08)
    # Neutral legend symbols denote the data choice in both program panels.
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=mark, color=c["muted"], linestyle="none",
                      markerfacecolor="none", markersize=8, label=label)
               for mark, label in [("o", "Catalog only"), ("x", "With correlations")]]
    fig.axes[0].legend(handles=handles, ncols=2, loc="lower center",
                       bbox_to_anchor=(.5, 1.10), frameon=False)
    fig.axes[-1].set_xlabel("Depth relative to the collapse (km)")


plotstyle.save("offsets", offsets, STUDY / "fig", figsize=(5.4, 6.8), nrows=2)
