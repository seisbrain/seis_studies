# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: main-cluster differences with each documented cause removed in turn.

    python -I scripts/42_oracle_figures.py            (from results/oracle_main_cluster.csv)
    python -I scripts/42_oracle_figures.py --redraw   (from fig/oracle_errors.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FLOOR = 0.01  # m: smaller differences are drawn here, on the log axis
LINES = {  # pair (results/oracle_comparison.csv): (label, program colour, line style)
    "study": ("seis / original (the study)", "seis", "-"),
    "rounded": ("seis, rounded model / original", "growclust", "--"),
    "original": ("original in double / original", "muted", "-."),
    "both": ("seis, rounded model / original in double", "seis", ":"),
}

def draw(data, theme):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.6), sharex=True, layout="constrained")
    t = THEMES[theme]
    for ax, column, limit in zip(axes, ("horizontal", "vertical"), (50, 100)):
        for key, (label, program, style) in LINES.items():
            x = np.maximum(np.sort(data.loc[data.pair == key, column].to_numpy()), FLOOR)
            c = t["muted"] if program == "muted" else colour(program, theme)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, ls=style, lw=1.6, label=label)
        ax.axvline(limit, color=t["muted"], ls="--", lw=1)
        ax.axhline(.9, color=t["muted"], ls=":", lw=1)
        ax.set(xscale="log", xlim=(FLOOR, 3000), ylim=(0, 1.01), ylabel=f"Fraction, {column}")
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", fontsize=10)
    axes[1].set_xlabel("Centred difference on the main cluster (m)")
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_errors", draw)
else:
    df = pd.read_csv(STUDY / "results" / "oracle_main_cluster.csv")  # sorted distributions
    save_figure("oracle_errors", draw, df[df.pair.isin(LINES)].reset_index(drop=True))
