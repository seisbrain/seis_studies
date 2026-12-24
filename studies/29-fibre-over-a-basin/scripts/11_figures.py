# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figure of the page: how far off the curves are along the cable, over the section.

    python -I scripts/11_figures.py            # from results/
    python -I scripts/11_figures.py --redraw   # the figure only, from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
#: Colour, marker and line of each ground.
LOOKS = {"layer": ("filterpicker", "x", ":"), "hill": ("obspy", "^", "--"),
         "basin": ("scipy", "o", "-"), "both": ("seis", "s", "-")}


def draw(data, theme):
    errors, section = data["errors"], data["section"]
    muted = THEMES[theme]["muted"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, height_ratios=[3, 3, 1.3], layout="constrained")
    for ax, (window, rows) in zip(axes, errors.groupby("window")):
        for name, (paint, marker, line) in LOOKS.items():
            r = rows[rows.ground == name].sort_values("x")
            c = colour(paint, theme)
            ax.plot(r.x, r["median"], marker=marker, ls=line, color=c, ms=5, lw=1.5, label=case.GROUNDS[name]["label"])
        ax.plot(rows.x.drop_duplicates(), rows.groupby("x").stated.median(), color=muted, lw=1.2, label="Stated by seis (median)")
        ax.set(yscale="log", ylim=(0.05, 300), ylabel="error of the curve (%)",
               title=f"Stretches of {window:.0f} m")
        ax.grid(True, axis="y")
        for edge in case.EDGES.values():
            ax.axvspan(edge - window / 2, edge + window / 2, color=muted, alpha=0.15, lw=0)
            ax.axvline(edge, color=muted, lw=1, ls="--")
    axes[0].legend(ncols=2, loc="upper center", framealpha=0.9)
    ax = axes[2]
    ax.fill_between(section.x, section.surface, 80, color=muted, alpha=0.35, lw=0)
    ax.fill_between(section.x, section.surface, section.bottom, where=section.bottom > section.surface,
                    color=colour("obspy", theme), alpha=0.8, lw=0)
    ax.text(700, 38, "soft, 250 m/s", ha="center", color=THEMES[theme]["text"])
    ax.text(180, 45, "rock, 900 m/s", ha="center", color=THEMES[theme]["text"])
    ax.set(ylim=(80, -25), xlim=(0, 2000), xlabel="middle of the stretch along the cable (m)", ylabel="depth (m)")
    return fig


if "--redraw" in sys.argv:  # a presentation fix: no raw data needed
    draw_figure("errors", draw)
    raise SystemExit

import ground  # noqa: E402

x = np.arange(0.0, 2001.0, 10.0)
top = ground.height("both", x)
found = pd.read_csv(STUDY / "results" / "curve_errors.csv")
save_figure("errors", draw, {
    "errors": found[found.ground.isin(LOOKS) & (found.blows == "near")][["ground", "window", "x", "median", "worst_tenth", "stated", "inside"]],
    "section": pd.DataFrame(dict(x=x, surface=top.round(2), bottom=(top + ground.soft_depth("both", x)).round(2)))})
