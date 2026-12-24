# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures of the page: how far off the curves are along the cable, over the section; and one
stretch of the cable by the blows of either end, with the true curves.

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
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, height_ratios=[3, 3, 1.2], layout="constrained")
    for ax, (window, rows) in zip(axes, errors.groupby("window")):
        for name, (paint, marker, line) in LOOKS.items():
            r = rows[rows.ground == name].set_index("x")
            r = r.reindex(np.arange(window / 2, case.CABLE["length"] - window / 2 + 1, case.MOVED)).reset_index()  # gaps stay gaps
            c = colour(paint, theme)
            ax.plot(r.x, r["median"], marker=marker, ls=line, color=c, ms=5, lw=1.5, label=case.GROUNDS[name]["label"])
            if name == "both":
                ax.plot(r.x, r.stated, color=THEMES[theme]["text"], lw=1.5, label="Stated by seis, basin and hill", zorder=5)
        ax.set(yscale="log", ylim=(0.05, 300), ylabel="error of the curve (%)",
               title=f"Stretches of {window:.0f} m")
        ax.grid(True, axis="y")
        for edge in case.EDGES.values():
            ax.axvspan(edge - window / 2, edge + window / 2, color=muted, alpha=0.15, lw=0)
            ax.axvline(edge, color=muted, lw=1, ls="--")
        for x, side, end in ((985, "right", "left"), (1015, "left", "right")):
            ax.text(x, 0.07, f"blows of the {end} end", ha=side, color=THEMES[theme]["text"])
        ax.axvline(1000, color=muted, lw=1, ls=":")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    ax = axes[2]
    ax.fill_between(section.x, section.surface, 80, color=muted, alpha=0.35, lw=0)
    ax.fill_between(section.x, section.surface, section.bottom, where=section.bottom > section.surface,
                    color=colour("obspy", theme), alpha=0.8, lw=0)
    ax.text(700, 38, "soft, 250 m/s", ha="center", color=THEMES[theme]["text"])
    ax.text(180, 45, "rock, 900 m/s", ha="center", color=THEMES[theme]["text"])
    ax.set(ylim=(80, -25), xlim=(0, 2000), xlabel="middle of the stretch along the cable (m)", ylabel="depth (m)")
    return fig


def draw_ends(data, theme):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6), sharex=True, sharey=True, layout="constrained")
    look = dict(near="left end", far="right end")
    for ax, way in zip(axes, ("near", "far")):
        image = data["image"].pivot(index="velocity", columns="frequency", values=way)
        shown = ax.pcolormesh(image.columns, image.index, image.to_numpy(), cmap="Greys" if theme == "light" else "Greys_r",
                              vmin=0, vmax=1, shading="nearest", rasterized=True)
        for mode, m in data["modes"].groupby("mode"):
            ax.plot(m.frequency, m.velocity, color=colour("seis", theme), lw=1.8, ls=("-", "--", ":")[int(mode)],
                    label=("true, slowest wave", "true, second mode", "true, third mode")[int(mode)])
        p = data["picks"][data["picks"].blows == way]
        ax.plot(p.frequency, p.velocity, "o", color=colour("filterpicker", theme), ms=5, label="picked")
        ax.set(title=f"Blows of the {look[way]}", xlabel="frequency (Hz)", ylim=(100, 1500), xlim=(2, 12))
    axes[0].set_ylabel("phase velocity (m/s)")
    fig.colorbar(shown, ax=axes, label="part of the largest at that frequency", shrink=0.8)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig


if "--redraw" in sys.argv:  # a presentation fix: no raw data needed
    draw_figure("errors", draw)
    draw_figure("ends", draw_ends)
    raise SystemExit

import ground  # noqa: E402
import observed  # noqa: E402

x = np.r_[np.arange(0.0, 2001.0, 10.0), [401.0, 1499.0]]
x.sort()
top = ground.height("both", x)
found = pd.read_csv(STUDY / "results" / "curve_errors.csv")
save_figure("errors", draw, {
    "errors": found[found.ground.isin(LOOKS) & (found.blows == "near")][["ground", "window", "x", "median", "worst_tenth", "stated", "inside"]],
    "section": pd.DataFrame(dict(x=x, surface=top.round(2), bottom=(top + ground.soft_depth("both", x)).round(2)))})

# One stretch over the level and the sloping floor, in the first draw.
NAME, LENGTH, MIDDLE = "both", 400.0, 900.0
records = observed.Records(NAME, 0)
image, picks = {}, []
for way in ("near", "far"):
    found = observed.images(records, MIDDLE - LENGTH / 2, MIDDLE + LENGTH / 2, way)
    mean = np.mean([i.data for i in found], axis=0)
    f, v = found[0].get_array("frequency"), found[0].get_array("velocity")
    keep = np.unique(np.searchsorted(np.sort(v), np.linspace(100, 1500, 90)).clip(0, len(v) - 1))
    mean, v = mean[np.argsort(v)][keep], np.sort(v)[keep]
    wanted = np.flatnonzero((f >= 2) & (f <= 12))[::2]
    image[way] = pd.DataFrame(mean[:, wanted], index=pd.Index(v, name="velocity"), columns=pd.Index(f[wanted], name="frequency")).stack()
    c = observed.curve(records, MIDDLE - LENGTH / 2, MIDDLE + LENGTH / 2, way)
    picks.append(pd.DataFrame(dict(blows=way, frequency=1 / c.period, velocity=c.velocity)))
true = pd.read_csv(STUDY / "results" / "true_curves.csv")
true = true[(true.ground == NAME) & (true.x == MIDDLE) & (true["mode"] < 3)][["frequency", "mode", "velocity"]]
save_figure("ends", draw_ends, {"image": pd.DataFrame(image).round(3).reset_index(), "modes": true, "picks": pd.concat(picks).round(3)})
