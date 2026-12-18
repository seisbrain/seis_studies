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

times = pd.read_csv(fig_dir / "activity.csv")


def draw(fig, c):
    ax = fig.axes[0]
    for name, color in [
        ("GaMMA", "muted"),
        ("seis", "hypoinverse"),
        ("SCSN", "reference"),
    ]:
        t = times.minute[times.catalog == name].sort_values()
        ax.step(
            [0, *t, 60],
            [0, *range(1, len(t) + 1), len(t)],
            where="post",
            label=name,
            color=c[color],
            lw=2,
        )
    ax.set(xlabel="Minutes after 00:00 UTC", ylabel="Cumulative events", xlim=(0, 60))
    ax.legend()


plotstyle.save("activity", draw, fig_dir, figsize=(6, 3.8))
