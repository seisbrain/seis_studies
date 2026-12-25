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
import case  # noqa: E402
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
WAY = {"truth": "True mechanisms", "polarities": "HASH, polarities", "ratios": "HASH, S/P ratios too",
       "tensor": "ISOLA, 2 km around", "tensor_below": "ISOLA, epicentre only"}
VOLUME = {"west": ("o", dict(light="#7a4fa3", dark="#b795e0")), "east": ("D", dict(light="#b35f00", dark="#e79b3f"))}
STRESS = {"default": "Each volume, defaults", "iterations": "Each volume, planes chosen", "field": "Both at once"}


def _rows(ax, labels, theme):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color=THEMES[theme]["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def mechanisms(data, theme):
    """Median (marker) and worst tenth (end of the line) of the angle to the truth, by grade."""
    heights = [data[data.events == e][["stations", "way"]].drop_duplicates().shape[0] for e in ("all", "largest")]
    fig, axes = plt.subplots(2, 1, figsize=(8, 1.9 + 0.55 * sum(heights)), sharex=True, layout="constrained", height_ratios=heights)
    for ax, events, title in zip(axes, ("all", "largest"), ("All events", "The 20 largest events of a draw")):
        d = data[data.events == events]
        order = list(d[["stations", "way"]].drop_duplicates().itertuples(index=False, name=None))
        for grades, sign, shift in (("all", "o", -0.14), ("A and B", "D", 0.14)):
            for r in d[d.grades == grades].itertuples():
                y = order.index((r.stations, r.way)) + (shift if events == "all" else 0)
                c = THEMES[theme]["text"] if r.way.startswith("tensor") else colour("hash", theme)
                mark = "s" if r.way.startswith("tensor") else sign
                ax.hlines(y, r.median, r.worst_tenth, color=c, lw=2)
                ax.plot(r.median, y, mark, color=c, ms=7, mfc=c if grades == "all" else THEMES[theme]["surface"], mew=1.8)
                ax.plot(r.worst_tenth, y, "|", color=c, ms=9, mew=2)
                if np.isfinite(r.median):
                    ax.annotate(f"{100 * r.share:.0f} %" if r.share >= 0.01 else f"{100 * r.share:.1f} %", (r.worst_tenth, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_title(title, loc="left")
        for mark, filled, name in (("o", True, "HASH, all grades"), ("D", False, "HASH, quality A and B"), ("s", True, "ISOLA")):
            c = THEMES[theme]["text"] if mark == "s" else colour("hash", theme)
            ax.plot([], [], mark, color=c, ms=7, mfc=c if filled else THEMES[theme]["surface"], mew=1.8, label=name)
        _rows(ax, [f"{WAY[w]}, {n} stations" for n, w in order], theme)
    axes[1].set(xlabel="Angle to the true mechanism (°)", xlim=(0, 130))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def directions(data, theme):
    """SHmax of the two volumes in each draw, from each set of mechanisms and in three ways."""
    order = list(data[["source", "stations", "grades"]].drop_duplicates().itertuples(index=False, name=None))
    data = data.assign(shown=(data.shmax_azimuth - 25 + 90) % 180 - 90 + 25)  # beside the truth, not half a turn away
    labels = [WAY[s] + (f",\n{n} stations, {'all' if g == 'all' else g}" if s in ("polarities", "ratios") else "") for s, n, g in order]
    fig, axes = plt.subplots(1, 3, figsize=(8, 1.4 + 0.62 * len(order)), sharex=True, sharey=True, layout="constrained")
    for ax, (way, title) in zip(axes, STRESS.items()):
        for (volume, (mark, c)), shift in zip(VOLUME.items(), (-0.14, 0.14)):
            d = data[(data.way == way) & (data.volume == volume)]
            ax.axvline(d.true.iloc[0], color=c[theme], lw=1, ls="--")
            for y, key in enumerate(order):
                g = d[(d.source == key[0]) & (d.stations == key[1]) & (d.grades == key[2])].shown.dropna()
                ax.plot(g, np.full(len(g), y + shift), mark, color=c[theme], ms=4, alpha=0.6, mew=0, label=f"{volume} volume" if y == 0 else None)
                draws = data.draw[(data.source == key[0]) & (data.stations == key[1])].nunique()
                if len(g) < draws:
                    ax.text(-20, y + shift, f"{len(g)} of {draws}", ha="left", va="center", fontsize=10)
        ax.set_title(title, loc="left", fontsize=10)
        _rows(ax, labels, theme)
    low, high = data.shown.min(), data.shown.max()
    axes[0].set(xlim=(min(-22, low - 5), max(72, high + 5)), xticks=[-20, 10, 40, 70])
    axes[1].set_xlabel("Direction of the largest horizontal compression (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig


if "--redraw" in sys.argv:
    draw_figure("mechanisms", mechanisms)
    draw_figure("directions", directions)
else:
    save_figure("mechanisms", mechanisms, pd.read_csv(RESULTS / "mechanisms.csv").query("grades in ('all', 'A and B')"))
    save_figure("directions", directions, pd.read_csv(RESULTS / "stress.csv")[["draw", "source", "stations", "grades", "volume", "way", "shmax_azimuth"]]
                .assign(true=lambda t: t.volume.map(case.VOLUMES.set_index("volume").shmax)))
