# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from the files in results/.

    python -I scripts/04_figures.py            # from results/
    python -I scripts/04_figures.py --redraw   # from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from figures import THEMES, draw_figure, save_figure  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
WHAT = {"ml": "ML", "mw": "Mw", "fc": "Corner frequency (log10)", "stress_drop": "Stress drop (log10)"}
STYLE = {"none": ("Clean records", ":", None), "noise": ("Noise", "-", "o"), "sites": ("Sites", "-", "s"),
         "both": ("Both", "-", "D"), "too deep": ("Both, 10 km too deep", "--", "v")}
INK = {"light": ["#5b6670", "#0f7f9f", "#b8641f", "#5646b8", "#b83280"], "dark": ["#9aa4ad", "#4fb8d6", "#e79a55", "#a99bf5", "#ee7fbd"]}


def errors(data, theme):
    """The mean error by magnitude, for each cause alone and together."""
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.6), sharex=True, layout="constrained")
    for ax, what in zip(axes.flat, WHAT):
        ax.axhline(0, color=t["muted"], lw=1)
        for (cause, (label, line, mark)), ink in zip(STYLE.items(), INK[theme]):
            g = data[(data.what == what) & (data.cause == cause)]
            ax.plot(g["size"], g.bias, ls=line, marker=mark, ms=5, color=ink, lw=1.8, label=label)
        ax.set_title(WHAT[what], loc="left")
        ax.grid(color=t["grid"])
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("True Mw")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean error")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def few_stations(data, theme):
    """ML of small events by the stations the default keeps: mean error with and without a limit."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    x = np.arange(len(data))
    ax.axhline(0, color=t["muted"], lw=1)
    for shift, name, label, mark, ink in ((-0.1, "default", "Default: ratio of 2 or more", "o", INK[theme][1]),
                                          (0.1, "without", "No limit (min_snr=0)", "D", INK[theme][2])):
        ax.vlines(x + shift, 0, data[f"{name}_bias"], color=ink, lw=2)
        ax.plot(x + shift, data[f"{name}_bias"], mark, color=ink, ms=8, label=label)
    ax.set_xticks(x, [f"{s}\n({n} event{'' if n == 1 else 's'})" for s, n in zip(data.stations, data.events)])
    ax.set(xlabel="Stations that the default keeps", ylabel="Mean error of ML")
    ax.grid(axis="y", color=t["grid"])
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    return fig


FIGURES = {"errors": errors, "few_stations": few_stations}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

a = pd.read_csv(RESULTS / "accuracy.csv")
save_figure("errors", errors, a[a.way == "default"][["cause", "what", "size", "bias"]])
f = pd.read_csv(RESULTS / "few_stations.csv").query("cause == 'both' and split == 'stations'").set_index("stations")
f = f.reindex([s for s in ("none", "1 or 2", "3 to 6", "7 to 11", "all 12") if s in f.index]).reset_index()
save_figure("few_stations", few_stations, f[["stations", "events", "default_bias", "without_bias"]])
