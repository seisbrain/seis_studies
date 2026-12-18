# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render the published plot data in both site themes."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
fig_dir = STUDY / "fig"

data = pd.read_csv(fig_dir / "residuals.csv")


def draw(fig, c):
    for ax, (name, g), limit in zip(
        fig.axes, data.groupby("sequence", sort=False), [50, 150]
    ):
        ax.ecdf(g.error_m, color=c["hypodd"], lw=2)
        ax.axhline(0.5, ls=":", color=c["muted"])
        ax.axvline(limit, ls="--", color=c["reference"])
        ax.set(title=name, xlabel="3D error (m)", xscale="log")
    fig.axes[0].set_ylabel("Fraction within distance")


plotstyle.save("residuals", draw, fig_dir, figsize=(6, 3.3), ncols=2, sharey=True)
