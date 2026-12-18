# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: the study's peak depths, from the original run here, with seis on its
own travel-time grids and on Grid2Time's.

    python -I scripts/41_oracle_figures.py            (from results/oracle_peaks.csv)
    python -I scripts/41_oracle_figures.py --redraw   (from fig/oracle_peaks.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]


def peaks(data, theme):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.axhspan(-5, -2, color=t["grid"], alpha=0.6, lw=0)
    ax.axhline(-5, color=t["muted"], ls="--", lw=1)
    ax.errorbar(data.block - 0.12, data.depth_original_km, yerr=data.depth_sd_original_km, fmt="o", ms=7,
                color=colour("nonlinloc", theme), capsize=3, lw=1.2, label="original NLLoc here, ± 1 σ")
    ax.plot(data.block + 0.06, data.depth_seis_km, "s", ms=6, color=colour("seis", theme), label="seis, its own grids")
    ax.plot(data.block + 0.18, data.depth_on_original_grids_km, "D", ms=6, mfc="none", mew=1.4,
            color=colour("seis", theme), label="seis on Grid2Time's grids")
    ax.set(xlabel="Observation block", ylabel="Depth (km)", xticks=data.block, ylim=(52, -7))
    ax.grid(True, lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=10)
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_peaks", peaks)
else:
    t = pd.read_csv(STUDY / "results" / "oracle_peaks.csv")
    own = t[t.comparison == "seis / original here (the oracle)"].set_index("block")
    on = t[t.comparison == "seis on the original's grids / original here"].set_index("block")
    data = own[["depth_original_km", "depth_sd_original_km", "depth_seis_km"]].assign(
        depth_on_original_grids_km=on.depth_seis_km).reset_index()
    save_figure("oracle_peaks", peaks, data)
