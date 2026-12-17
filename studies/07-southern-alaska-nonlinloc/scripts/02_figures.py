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
    data = pd.read_csv(STUDY / "fig" / "peaks.csv")
    ax = fig.axes[0]
    ax.axhspan(data.top.iloc[0], data.near_top.iloc[0], color=c["fill"])
    ax.scatter(data.block, data.ref_depth_km, facecolors="none", edgecolors=c["reference"],
               s=150, label="Archive")
    ax.scatter(data.block, data.depth_km, marker="x", color=c["nonlinloc"],
               s=52, label="NonLinLoc")
    ax.set(xlabel="Observation block", ylabel="Peak depth below sea level (km)",
           xticks=data.block)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.legend(loc="center right")


plotstyle.save("peaks", draw, STUDY / "fig", figsize=(5, 3.8))
