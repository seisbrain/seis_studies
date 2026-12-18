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
    data = pd.read_csv(STUDY / "fig" / "picks.csv")
    ax = fig.axes[0]
    ax.axvline(0, color=c["reference"], ls="--", lw=1.2)
    # Stagger repeated stations to keep closely timed arrivals visible.
    station = data.groupby("station")
    row = station.ngroup() + .14 * (station.cumcount() - (station.error.transform("size")-1)/2)
    ax.scatter(data.error, row, s=34, color=c["filterpicker"], alpha=.8)
    ax.set_yticks(range(station.ngroups), data.station.unique())
    ax.set_xlabel("Associated P minus reviewed P (s)")
    ax.invert_yaxis()
    ax.set_axisbelow(True)


plotstyle.save("picks", draw, STUDY / "fig", figsize=(5.1, 5.2))
