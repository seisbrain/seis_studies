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
    data = pd.read_csv(STUDY / "fig" / "residuals.csv")
    ax = fig.axes[0]
    bounds = [data.min().min(), data.max().max()]
    ax.plot(bounds, bounds, ls="--", color=c["reference"], lw=1.2)
    ax.scatter(data.reference, data.residual, color=c["hypoinverse"], s=30, alpha=.75)
    ax.set(xlabel="Residual in the archive (s)", ylabel="Residual in seis (s)", aspect="equal")
    ax.set_axisbelow(True)


plotstyle.save("residuals", draw, STUDY / "fig", figsize=(4.6, 4.4))
