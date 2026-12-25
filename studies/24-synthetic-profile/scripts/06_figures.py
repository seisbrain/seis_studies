# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures: fig/{curves,profiles}.{png,dark.png} and their data."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from figures import THEMES, save_figure  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
DAY = 60 * case.HOURS
SITES = {site: label for site, (label, _) in case.SITES.items()}
#: shots, noise from all around, noise from one side; and markers that tell them apart too
COLOURS = {"light": ["#b4441f", "#1f68bc", "#b08e15"], "dark": ["#c55d41", "#5894e0", "#bc990c"]}


def curves():
    c = pd.read_csv(RESULTS / "curves.csv")
    c = c[(c.velocity_type == "phase") & ((c.what == "shots") | ((c.what == "line") & (c.minutes == DAY) & (c.kind != "near and far")))]
    t = pd.read_csv(RESULTS / "true_curves.csv").query("velocity_type == 'phase' and period <= 0.4 and velocity <= 900")

    def draw(data, theme):
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.6), sharex=True, layout="constrained")
        for ax, (site, label) in zip(axes, SITES.items()):
            for mode, m in data["true"][data["true"].site == site].groupby("mode"):
                ax.plot(1 / m.period, m.velocity, color=THEMES[theme]["text"], lw=1.6 if mode == 0 else 0.9, ls="-" if mode == 0 else ":",
                        label={0: "truth", 1: "truth, higher modes"}.get(mode))
            mine = data["picked"][data["picked"].site == site]
            for (kind, name, mark), colour in zip((("blows", "shots", "o"), ("all around", "a day of noise from all around", "s"),
                                                   ("one side", "a day of noise from one side", "^")), COLOURS[theme]):
                p = mine[mine.kind == kind]
                ax.plot(1 / p.period, p.velocity, mark, ms=3.5, alpha=0.5, mew=0, color=colour, label=name)
            ax.set(xscale="log", yscale="log", ylim=(150, 900), xlim=(2.8, 45), title=label, ylabel="Phase velocity (m/s)")
            ax.set_yticks([200, 300, 400, 600, 800], ["200", "300", "400", "600", "800"])
            ax.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
            ax.minorticks_off()
            ax.grid(True)
        axes[1].set_xlabel("Frequency (Hz)")
        leg = axes[0].legend(loc="upper right", markerscale=2)
        for h in leg.legend_handles:
            h.set_alpha(1)
        return fig

    save_figure("curves", draw, {"picked": c[["site", "kind", "draw", "period", "velocity"]], "true": t.drop(columns="velocity_type").round(5)})


def profiles():
    p = pd.read_csv(RESULTS / "profiles.csv").query("setting == 'default' and start == 'third'")
    p = p[p.way.isin(["shots", "line, day", "shots and line"])]
    truth = pd.concat(m.assign(site=s) for s, (_, m) in case.SITES.items())[["site", "depth_min", "vs"]]

    def draw(data, theme):
        fig, axes = plt.subplots(2, 3, figsize=(8.0, 8.4), sharex=True, sharey=True, layout="constrained")
        colour = COLOURS[theme]
        for row, (site, label) in zip(axes, SITES.items()):
            t = data["truth"][data["truth"].site == site]
            for ax, way, name, c in zip(row, ("shots", "line, day", "shots and line"), ("shots", "a day of noise", "both"), (colour[0], colour[1], colour[1])):
                mine = data["found"][(data["found"].site == site) & (data["found"].way == way)]
                for draw_, d in mine.groupby("draw"):
                    edges = np.r_[d.top, d.bottom.iloc[-1]]
                    if draw_ == 0:
                        ax.fill_betweenx(edges, *(np.r_[v, v.iloc[-1]] for v in (d.vs - d.vs_uncertainty, d.vs + d.vs_uncertainty)),
                                         step="post", color=c, alpha=0.25, lw=0, label="stated error, one draw")
                    ax.step(np.r_[d.vs, d.vs.iloc[-1]], edges, where="pre", color=c, lw=0.9, alpha=0.8, label="found, all draws" if draw_ == 0 else None)
                ax.step(np.r_[t.vs, t.vs.iloc[-1]], np.r_[t.depth_min, 200.0], where="pre", color=THEMES[theme]["text"], lw=1.8, label="truth")
                ax.set(ylim=(80, 0), xlim=(0, 1200), title=f"{label}:\n{name}")
                ax.grid(True)
            row[0].set_ylabel("Depth (m)")
        for ax in axes[1]:
            ax.set_xlabel("S velocity (m/s)")
        axes[0, 0].legend(loc="lower left")
        return fig

    save_figure("profiles", draw, {"found": p[["site", "way", "draw", "top", "bottom", "vs", "vs_uncertainty"]], "truth": truth})


if __name__ == "__main__":
    curves()
    profiles()
