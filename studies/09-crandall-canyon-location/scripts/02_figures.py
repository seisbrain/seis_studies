# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both site themes from the saved plot tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]


def draw(fig, c):
    data = pd.read_csv(STUDY / "fig" / "depths.csv")
    ids = list(data.event_id.unique())
    for ax, phases in zip(fig.axes, ["P", "PS"]):
        ax.axvspan(data.low_km.iloc[0], data.high_km.iloc[0], color=c["fill"])
        for name, marker, offset in [("Hypoinverse", "o", -.14), ("NonLinLoc", "D", .14)]:
            g = data[(data.program == name) & (data.phases == phases)]
            color = c[name.lower()]
            y = np.array([ids.index(i) for i in g.event_id]) + offset
            ax.scatter(g.paper_depth, y, marker=marker, s=44, edgecolors=color,
                       facecolors=["none" if flag else color for flag in g.flag], label=name)
        ax.set(yticks=range(len(ids)), yticklabels=ids, title="P only" if phases=="P" else "P and S")
        ax.invert_yaxis()
        ax.set_axisbelow(True)
    fig.axes[0].legend(loc="upper right")
    fig.axes[-1].set_xlabel("Depth below the 3.1 km datum (km)")


plotstyle.save("depths", draw, STUDY / "fig", figsize=(5.4, 6.7), nrows=2, sharex=True)
