# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from the files in results/.

    python -I scripts/06_figures.py            # from results/
    python -I scripts/06_figures.py --redraw   # from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from figures import THEMES, draw_figure, save_figure  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
PICKERS = {"PhaseNet": "o", "EQTransformer": "s", "FilterPicker": "D", "STA/LTA": "v"}
INK = {"light": ["#0f7f9f", "#5646b8", "#b8641f", "#5b6670"], "dark": ["#4fb8d6", "#a99bf5", "#e79a55", "#9aa4ad"]}


def found(data, theme):
    """The share of events found, by size: a row for each associator, a column for each hour."""
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4), sharex=True, sharey=True, layout="constrained")
    for row, associator in zip(axes, ("Octo", "REAL")):
        for ax, hour in zip(row, ("quiet", "busy")):
            for (picker, mark), ink in zip(PICKERS.items(), INK[theme]):
                g = data[(data.associator == associator) & (data.hour == hour) & (data.picker == picker)]
                ax.plot(g.middle, 100 * g.share, marker=mark, ms=5, lw=1.8, color=ink, label=picker)
            ax.axhline(90, color=t["muted"], lw=1, ls="--")
            ax.set_title(f"{associator}, {hour} hour", loc="left")
            ax.grid(color=t["grid"])
            ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("True Mw")
    for ax in axes[:, 0]:
        ax.set_ylabel("Events found (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig


def picks(data, theme):
    """The share of P and S arrivals picked, by how far they stand out of the noise."""
    t = THEMES[theme]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    names = list(dict.fromkeys(data.snr))
    for ax, phase in zip(axes, "PS"):
        for k, ((picker, mark), ink) in enumerate(zip(PICKERS.items(), INK[theme])):
            g = data[(data.phase == phase) & (data.picker == picker)]
            ax.plot(np.arange(len(names)), 100 * g.share, marker=mark, ms=5, lw=1.8, color=ink, label=picker)
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_title(f"{phase} waves", loc="left")
        ax.set_xlabel("Largest motion over the noise")
        ax.grid(color=t["grid"])
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Arrivals picked (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig


FIGURES = {"found": found, "picks": picks}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

e = pd.read_csv(RESULTS / "events_by_size.csv").query("hour in ('quiet', 'busy') and associator in ('Octo', 'REAL') and events > 0")
e["middle"] = e["size"].str.split(" to ").str[0].astype(float) + 0.25
save_figure("found", found, e[["hour", "picker", "associator", "middle", "events", "share"]])
save_figure("picks", picks, pd.read_csv(RESULTS / "picks_by_snr.csv").query("hour == 'quiet'")[["picker", "phase", "snr", "arrivals", "share"]])
