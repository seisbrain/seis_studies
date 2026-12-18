# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both site themes from the saved plot tables."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]


def scaling(fig, c):
    data = pd.read_csv(STUDY / "fig" / "scaling.csv")
    ax = fig.axes[0]
    ax.fill_between(data.mw, data.low, data.high, color=c["fill"], label="0.1–10 MPa")
    ax.plot(data.mw, data.central, ls="--", color=c["reference"], label="1 MPa")
    for main, marker, size, label in [(False, "o", 46, "Other events"), (True, "*", 175, "Collapse")]:
        g = data[data.collapse == main]
        ax.scatter(g.mw, g.fc, marker=marker, s=size, color=c["seis"], label=label, zorder=3)
    ax.set(xlabel="Fitted Mw", ylabel="Corner frequency (Hz)", yscale="log")
    ax.legend(loc="upper right")


def shaking(fig, c):
    data = pd.read_csv(STUDY / "fig" / "shaking.csv")
    ax = fig.axes[0]
    ax.barh(data.network + "." + data.station, data.mm_per_s, color=c["seis"])
    ax.set_xlabel("Peak component velocity (mm/s)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)


plotstyle.save("scaling", scaling, STUDY / "fig", figsize=(5, 4))
plotstyle.save("shaking", shaking, STUDY / "fig", figsize=(5, 5.2))


def comparison(fig, c):
    data = pd.read_csv(STUDY / "fig" / "comparison.csv")
    labels = data.network + "." + data.station
    for ax, key, title in zip(fig.axes, ["mw", "fc", "t_star"],
                              ["Mw", "Corner frequency (Hz)", "Attenuation t* (s)"]):
        a, b = data[key], data["reference_" + key]
        ax.hlines(labels, a, b, color=c["muted"])
        ax.scatter(a, labels, color=c["seis"], marker="o", s=46, label="seis", zorder=3)
        ax.scatter(b, labels, facecolors="none", edgecolors=c["sourcespec"],
                   marker="s", linewidth=1.6, s=90, label="SourceSpec", zorder=4)
        ax.set_xlabel(title)
        ax.margins(y=.2, x=.08)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
    fig.axes[0].legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1), frameon=False)


plotstyle.save("comparison", comparison, STUDY / "fig", figsize=(5.4, 6.7), nrows=3)
