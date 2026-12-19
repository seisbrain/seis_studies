# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles' figure: the study's depth figure with the originals' depths beside seis's.

    python -I scripts/41_oracle_figures.py            (from results/oracle_locations.csv)
    python -I scripts/41_oracle_figures.py --redraw   (from fig/oracle_depths.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
PANELS = [("Hypoinverse", "P"), ("NonLinLoc", "P"), ("Hypoinverse", "PS"), ("NonLinLoc", "PS")]


def depths(data, theme):
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), sharex=True, sharey=True, layout="constrained")
    handles = {}
    events = sorted(data.event.unique())
    for ax, (program, phases) in zip(axes.flat, PANELS):
        g = data[(data.program == program) & (data.phases == phases)]
        ax.axhspan(0.14, 0.85, color=t["grid"], alpha=0.7, lw=0)
        for run, marker, c, dx in (("original", "o", colour(program.lower(), theme), -0.12),
                                   ("seis", "s", colour("seis", theme), 0.12)):
            r = g[g.run == run].set_index("event").reindex(events)
            label = f"original {program}" if run == "original" else "seis"
            (handles[label],) = ax.plot([i + dx for i in range(len(events))], r.paper_depth, marker, ms=6, color=c,
                                        ls="none", label=label)
        ax.set(title=f"{program}, {'P' if phases == 'P' else 'P + S'}", ylim=(24, -0.5))
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    fig.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=3, fontsize=10)
    for ax in axes[1]:
        ax.set_xticks(range(len(events)), events, rotation=60)
        ax.set_xlabel("Event")
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth below 3.1 km datum (km)")
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_depths", depths)
else:
    t = pd.read_csv(STUDY / "results" / "oracle_locations.csv")
    t = t[t.run.isin(["seis", "original"])]
    data = t.assign(event=t.event_id.str.split("/").str[-1])[["program", "phases", "run", "event", "paper_depth"]]
    save_figure("oracle_depths", depths, data.reset_index(drop=True))
