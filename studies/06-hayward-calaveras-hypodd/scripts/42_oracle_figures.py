# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: the study's residual figure against the original run here.

    python -I scripts/42_oracle_figures.py            (from results/oracle_*.csv)
    python -I scripts/42_oracle_figures.py --redraw   (from fig/oracle_*.csv only)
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
LINES = {  # pair (results/oracle_events.csv): (label, colour, line style)
    "seis / original here (the oracle)": ("seis / original here", "seis", "-"),
    "seis / original's bundled file (the study)": ("seis / bundled file (the study)", "hypodd", "--"),
    "original here / bundled file": ("original here / bundled file", "muted", ":"),
}


def residuals(data, theme):
    t = THEMES[theme]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True, layout="constrained")
    for ax, (name, limit) in zip(axes, (("Hayward", 50), ("Calaveras", 150))):
        for key, (label, program, style) in LINES.items():
            x = np.maximum(np.sort(data.loc[(data.example == name) & (data.pair == key), "relative_m"].to_numpy()), FLOOR)
            c = t["muted"] if program == "muted" else colour(program, theme)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, ls=style, lw=1.6, label=label)
        ax.axvline(limit, color=t["muted"], ls="--", lw=1)
        ax.axhline(0.5, color=t["muted"], ls=":", lw=1)
        ax.set(title=name, xscale="log", xlim=(FLOOR, 1000), ylim=(0, 1.01), xlabel="Centred 3D difference (m)")
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Fraction of events")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=10)
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_residuals", residuals)
else:
    ev = pd.read_csv(STUDY / "results" / "oracle_events.csv")
    save_figure("oracle_residuals", residuals, ev[ev.pair.isin(LINES)].reset_index(drop=True))
