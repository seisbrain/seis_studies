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

angles = pd.read_csv(fig_dir / "rotations.csv")


def draw(fig, c):
    for ax, suffix, title in zip(
        fig.axes, ["", "_own_uncertainty"], ["Default: 0.01 s", "Each pick's own"]
    ):
        for name, color, style in [
            ("control", "reference", "-"),
            ("automatic", "hash", "-"),
            ("restricted", "seis", "--"),
        ]:
            series = angles[name + suffix if name != "control" else name].dropna()
            ax.ecdf(
                series,
                color=c[color],
                label=f"{name.capitalize()} ({len(series)})",
                ls=style,
                lw=2,
            )
        ax.axvline(35, color=c["muted"], ls=":")
        ax.set(
            title=title, xlabel="Rotation from SCSN (°)", xlim=(0, 70), ylim=(0, 1.04)
        )
        ax.legend(loc="lower right", fontsize=9)
    fig.axes[0].set_ylabel("Fraction of solutions")


plotstyle.save("rotations", draw, fig_dir, figsize=(6.9, 3.8), ncols=2, sharey=True)

coverage = pd.read_csv(fig_dir / "coverage.csv")


def draw_coverage(fig, c):
    ax = fig.axes[0]
    for i, r in enumerate(coverage.itertuples()):
        ax.barh(
            i,
            r.joint,
            height=0.48,
            color=c["hash"],
            label="Network decided" if not i else None,
        )
        ax.barh(
            i,
            r.added,
            left=r.joint,
            height=0.48,
            color=c["seis"],
            label="Network undecided" if not i else None,
        )
        ax.text(r.decided + 35, i, f"{r.decided:,}", va="center", color=c["fg"])
    ax.set(
        yticks=[0, 1],
        yticklabels=["Default: 0.01 s", "Each pick's own"],
        ylim=(1.55, -0.9),
        xlim=(0, 2210),
        xlabel="Automatic P decisions",
    )
    ax.legend(loc="upper center", frameon=False, ncols=2)


plotstyle.save("coverage", draw_coverage, fig_dir, figsize=(6.5, 2.9))
