# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: seis's residuals minus the oracle's, in seis's default and legacy modes.

    python -I scripts/41_oracle_figures.py            (from results/oracle_residuals.csv)
    python -I scripts/41_oracle_figures.py --redraw   (from fig/oracle_residuals.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]


def draw(data, theme):
    fig, ax = plt.subplots(figsize=(6.4, 5), layout="constrained")
    t, c = THEMES[theme], colour("seis", theme)
    ax.axhspan(-5, 5, color=t["grid"], lw=0, label="±5 ms: the archive's rounding")
    for mode, marker, face, label in (("default", "o", c, "seis, default mode"),
                                      ("legacy", "s", "none", "seis, legacy mode")):
        for phase, size in (("p", 5), ("s", 8)):
            d = data[data.phase == phase]
            ax.plot(d.distance / 1000, 1000 * d[f"{mode}_difference"], marker, ms=size, mfc=face, mec=c,
                    mew=1.1, ls="none", label=f"{label}, {phase.upper()}")
    ax.set(xscale="log", xlabel="Epicentral distance (km)", ylabel="seis minus Hypoinverse 1.41 residual (ms)")
    ax.axhline(0, color=t["muted"], lw=.8)
    ax.grid(True, lw=.5)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=2, fontsize=10)
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_residuals", draw)
else:
    df = pd.read_csv(STUDY / "results" / "oracle_residuals.csv")
    weighted = df[(df.default_weight > 0) | (df.legacy_weight > 0)]
    save_figure("oracle_residuals", draw, weighted[["id", "phase", "distance", "default_difference",
                                                     "legacy_difference"]])
