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
PROGRAM = {"hypoinverse": "Hypoinverse", "hypodd": "HypoDD", "growclust": "GrowClust"}
SHAPE = {"hypoinverse": "o", "hypodd": "s", "growclust": "D"}
DATA = {"picks": "Picks alone", "picks and delays": "Picks and delays"}
MODEL = {"mean": "mean model", "textbook": "textbook's model"}


def sections(data, theme):
    """Along the strike: each event across the faults and in depth, as true and as found."""
    t = THEMES[theme]
    panels = list(dict.fromkeys(data.panel))
    fig, axes = plt.subplots(len(panels), 2, figsize=(7.5, 2.5 * len(panels) + 0.5), sharex="col", sharey=True, layout="constrained")
    for column, name in zip(axes.T, case.CASES):
        for ax, panel in zip(column, panels):
            g = data[(data.case == name) & (data.panel == panel)]
            for fault, mark in zip(case.CASES[name], "ox"):
                h = g[g.fault == fault]
                ax.plot(h.across, h.depth / 1e3, mark, ms=5, mew=1.5, mfc="none",
                        color=t["text"] if mark == "o" else "#e0703a", label=f"On fault {fault}")
            ax.set_title(panel, loc="left")
            ax.grid(color=t["grid"])
            ax.set_axisbelow(True)
        true = case.FAULTS[case.CASES[name][1]]
        column[0].set_title(f"{true:g} m apart\n{panels[0]}", loc="left")
        column[0].legend(frameon=False, loc="upper right")
        column[-1].set(xlabel="Across the faults (m)", xlim=(-700, 1200))
    for ax in axes[:, 0]:
        ax.set(ylabel="Depth (km)", ylim=(8.8, 5.2))
    return fig


def told_apart(data, theme):
    """The share of events nearer to their own fault: mean of the draws, and their range."""
    t = THEMES[theme]
    rows = list(dict.fromkeys(data.row))
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.55 * len(rows) + 1.6), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, case.CASES):
        ax.axvline(50, color=t["muted"], ls="--", lw=1.2)
        for program, g in data[data.case == name].groupby("program", sort=False):
            y = np.array([rows.index(r) for r in g.row]) + {"hypodd": -0.14, "growclust": 0.14}.get(program, 0)
            ax.hlines(y, 100 * g.own_fault_least, 100 * g.own_fault_most, color=colour(program, theme), lw=2)
            ax.plot(100 * g.own_fault, y, SHAPE[program], color=colour(program, theme), ms=7, label=PROGRAM[program])
        ax.set(title=f"{case.FAULTS[case.CASES[name][1]]:g} m apart", xlabel="Nearer to their own fault (%)",
               yticks=range(len(rows)), yticklabels=rows, ylim=(len(rows) - 0.5, -0.5))
        ax.grid(axis="x", color=t["grid"])
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


FIGURES = {"sections": sections, "told_apart": told_apart}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

r = pd.read_parquet(RESULTS / "relative.parquet")
r = r[(r.draw == 1) & (r.model == "mean") & (r.settings == "default") & r.relocated]
true = pd.read_csv(RESULTS / "events.csv").set_index("event")
r["depth"] = true.depth[r.event].to_numpy() + r.depth_error.to_numpy()
truth = r[r.program == "hypoinverse"].drop_duplicates(["case", "event"]).assign(panel="The truth")
truth["across"], truth["depth"] = truth.fault.map(case.FAULTS), true.depth[truth.event].to_numpy()
panels = [truth]
for panel, program, data in (("First locations (Hypoinverse)", "hypoinverse", "picks"), ("HypoDD, picks alone", "hypodd", "picks"),
                             ("HypoDD, picks and delays", "hypodd", "picks and delays"),
                             ("GrowClust, picks and delays", "growclust", "picks and delays")):
    panels.append(r[(r.program == program) & (r.data == data)].assign(panel=panel))
save_figure("sections", sections, pd.concat(panels)[["case", "panel", "event", "fault", "across", "depth"]].round(1))

f = pd.read_csv(RESULTS / "faults.csv").query("settings == 'default'")
f["row"] = [f"{'First locations' if p == 'hypoinverse' else DATA[d]},\n{MODEL[m]}" for p, d, m in zip(f.program, f.data, f.model)]
save_figure("told_apart", told_apart, f[["case", "row", "program", "own_fault", "own_fault_least", "own_fault_most"]])
