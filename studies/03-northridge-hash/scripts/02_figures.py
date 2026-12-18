# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both site themes from the saved plot tables."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]


def draw(fig, c):
    data = pd.read_csv(STUDY / "fig" / "rotations.csv")
    titles = ["Measured angles", "Modeled angles", "With S/P", "S/P, no gap limits"]
    for ax, title, (_, g) in zip(fig.axes, titles, data.groupby("run", sort=False)):
        ax.axhline(g.limit.iloc[0], color=c["reference"], ls="--")
        ax.plot(g["rank"], g.rotation, "o", ms=4, color=c["hash"])
        ax.set(title=title, ylim=(-1, 39), xticks=[1, 8, 16, 24])
    fig.supxlabel("Rank by rotation")
    fig.supylabel("Kagan angle (°)")


plotstyle.save("rotations", draw, STUDY / "fig", figsize=(5.6, 4.6),
               nrows=2, ncols=2, sharex=True, sharey=True)
