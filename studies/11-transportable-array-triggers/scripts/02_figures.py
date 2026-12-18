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
    data = pd.read_csv(STUDY / "fig" / "shifts.csv")
    ax = fig.axes[0]
    ax.bar(data.left, data["count"], data.right-data.left, align="edge",
           color=c["muted"], edgecolor=c["background"])
    ax.axvline(data.p95.iloc[0], ls="--", color=c["reference"], label="Shifted 95th percentile")
    ax.axvline(data.observed.iloc[0], lw=2.5, color=c["seis"], label="Observed")
    ax.set(xlabel="Coincident pairs per shared live day", ylabel="Number of shifts")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.61, 1))


plotstyle.save("shifts", draw, STUDY / "fig", figsize=(5.2, 3.6))
