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

errors = pd.read_csv(fig_dir / "errors.csv")


def draw(fig, c):
    for ax, name, limit in zip(fig.axes, errors, [50, 100]):
        ax.ecdf(errors[name], color=c["seis"], lw=2)
        ax.axvline(limit, color=c["reference"], ls="--")
        ax.axhline(0.9, color=c["muted"], ls=":")
        ax.set(
            xlabel=f"{name.capitalize()} error (m)",
            xlim=(0, limit * 1.35),
            ylim=(0, 1.04),
        )
        beyond = errors[name] > limit * 1.35
        if beyond.any():  # the axis stops short of the tail: say how much is cut
            ax.annotate(
                f"{beyond.sum()} beyond the axis,\nlargest {errors[name].max():,.0f} m",
                xy=(0.70, 0.06), xycoords="axes fraction", ha="right", va="bottom",
                fontsize="small", color=c["muted"],
            )
    fig.axes[0].set_ylabel("Fraction within distance")


plotstyle.save("errors", draw, fig_dir, figsize=(6.4, 3.4), ncols=2, sharey=True)
