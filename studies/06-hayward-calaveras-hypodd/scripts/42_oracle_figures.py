# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figures: the study's residual figure against the original run here, and example
2 iteration by iteration with the weights of iteration 12.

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
    "seis / original, both without distance cutoffs (experiment)": ("seis / original, no distance cutoffs", "seis", "-."),
}


def residuals(data, theme):
    t = THEMES[theme]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True, layout="constrained")
    for ax, (name, limit) in zip(axes, (("Hayward", 50), ("Calaveras", 150))):
        for key, (label, program, style) in LINES.items():
            x = np.maximum(np.sort(data.loc[(data.example == name) & (data.pair == key), "relative_m"].to_numpy()), FLOOR)
            c = t["muted"] if program == "muted" else colour(program, theme)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, ls=style, lw=1.6, label=label,
                    alpha=0.8 if style == "-." else 1)
        ax.axvline(limit, color=t["muted"], ls="--", lw=1)
        ax.axhline(0.5, color=t["muted"], ls=":", lw=1)
        ax.set(title=name, xscale="log", xlim=(FLOOR, 1000), ylim=(0, 1.01), xlabel="Centred 3D difference (m)")
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Fraction of events")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=10)
    return fig


def iterations(data, theme):
    t = THEMES[theme]
    it, w = data["iterations"], data["weights"]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), layout="constrained")
    ax = axes[0]
    ax.plot(it.iteration, it.median_abs_dz_m, color=colour("seis", theme), marker="o", lw=1.6)
    for b in (5.5, 10.5, 15.5, 20.5):
        ax.axvline(b, color=t["muted"], ls=":", lw=1)
    ax.axvspan(10.5, 25.5, color=t["grid"], alpha=0.6, lw=0)
    ax.text(11.3, 2, "sets 3 to 5: cross-correlation data at full\nweight, distance cutoff 2, 2 and 0.3 km", fontsize=10, va="bottom")
    ax.set(xlim=(0.5, 25.5), ylim=(0, 55), xlabel="Iteration (sets of five)", ylabel="Median |depth difference| (m)",
           title="Example 2: seis against the original after each iteration")
    ax.grid(True, lw=.5)
    ax.set_axisbelow(True)
    ax = axes[1]
    u = np.linspace(0, 1, 201)
    ax.plot(u, (1 - u ** 5) ** 5, color=t["muted"], lw=1.4, label="(1 − u⁵)⁵")
    ax.plot(u, (1 - u ** 3) ** 3, color=t["muted"], lw=1.4, ls="--", label="(1 − u³)³")
    ax.plot([0, 1, 1], [1, 1, 0], color=colour("seis", theme), lw=1.6, label="seis, cc P and S")
    g = w[w.kind_name == "ct P"]
    ax.scatter(g.u_median, g.seis_ratio_median, marker="v", s=30, color=colour("seis", theme), label="seis, ct P",
               zorder=3)
    for kind, marker in (("cc P", "o"), ("cc S", "s"), ("ct P", "^")):
        g = w[w.kind_name == kind]
        ax.scatter(g.u_median, g.ratio_median, marker=marker, s=30, color=colour("hypodd", theme),
                   facecolor="none" if kind == "cc S" else colour("hypodd", theme), label=f"original, {kind}", zorder=3)
    ax.set(xlim=(0, 1.02), ylim=(-0.02, 1.08), xlabel="Separation at the iteration's start over the distance cutoff, u",
           ylabel="Weight / (input weight × type weight)", title="Iteration 12: the weights against separation")
    ax.grid(True, lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=10, ncols=2)
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_residuals", residuals)
    draw_figure("oracle_iterations", iterations)
else:
    ev = pd.read_csv(STUDY / "results" / "oracle_events.csv")
    save_figure("oracle_residuals", residuals, ev[ev.pair.isin(LINES)].reset_index(drop=True))
    it = pd.read_csv(STUDY / "results" / "oracle_iterations.csv")[["iteration", "slope", "median_abs_dz_m"]]
    w = pd.read_csv(STUDY / "results" / "oracle_weights.csv")
    w = w[(w.run == "iteration 12") & (w.rows >= 3) & w.kind_name.isin(["cc P", "cc S", "ct P"])]
    save_figure("oracle_iterations", iterations, {"iterations": it, "weights": w[["kind_name", "u_median", "rows", "ratio_median", "seis_ratio_median"]]})
