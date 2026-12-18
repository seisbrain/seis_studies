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


def render(name, x, y):
    table = pd.read_csv(fig_dir / f"{name}.csv")

    def draw(fig, c):
        for ax, (catalog, color) in zip(
            fig.axes,
            [
                ("UUSS", "muted"),
                ("Pang", "reference"),
                ("GrowClust", "growclust"),
                ("HypoDD", "hypodd"),
            ],
        ):
            g = table[table.catalog == catalog]
            ax.scatter(g[x], g[y], s=12, color=c[color], alpha=0.75, edgecolors="none")
            ax.set_title(f"{catalog} · {len(g)}")
            ax.set_aspect("equal", adjustable="box")
        if y == "depth":
            fig.axes[0].invert_yaxis()
        fig.supxlabel(f"{x.capitalize()} (km)", fontsize=11)
        fig.supylabel(f"{y.capitalize()} (km)", fontsize=11)

    plotstyle.save(
        name,
        draw,
        fig_dir,
        figsize=(6.6, 6),
        ncols=2,
        nrows=2,
        sharex=True,
        sharey=True,
    )


render("map", "east", "north")
render("east", "east", "depth")
render("north", "north", "depth")
