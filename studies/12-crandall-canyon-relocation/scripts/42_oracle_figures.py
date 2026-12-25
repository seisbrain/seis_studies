# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles' figure: the study's offsets figure with the original programs beside seis
(and GrowClust's double-precision build, scripts/40_build_growclust_f64.sh).

    python -I scripts/42_oracle_figures.py            (from results/oracle_events.csv)
    python -I scripts/42_oracle_figures.py --redraw   (from fig/oracle_offsets.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
COLLAPSE = "smi:local/248839"
PANELS = [("GrowClust", "catalog"), ("GrowClust", "combined"), ("HypoDD", "catalog"), ("HypoDD", "combined")]


def offsets(data, theme):
    t = THEMES[theme]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharey=True, layout="constrained")
    events = sorted(data.event.unique())
    handles = {}
    for ax, (program, mode) in zip(axes.flat, PANELS):
        g = data[(data.program == program) & (data["mode"] == mode)]
        ax.axvspan(-0.8, 0.8, color=t["grid"], alpha=0.7, lw=0)
        ax.axvline(0, color=t["muted"], lw=1, ls="--")
        if g.empty:
            ax.text(0.5, 0.5, "the collapse is in no cluster", transform=ax.transAxes, ha="center", color=t["muted"])
        for run, marker, c, dy in (("original", "o", colour(program.lower(), theme), -0.18),
                                   ("seis", "s", colour("seis", theme), 0.0),
                                   ("double-precision original", "x", t["muted"], 0.18)):
            r = g[g.run == run].set_index("event").reindex(events)
            if r.relative_depth.isna().all():
                continue
            label = {"original": f"original {program}", "seis": "seis"}.get(run, "GrowClust in double precision")
            (handles[label],) = ax.plot(r.relative_depth, [i + dy for i in range(len(events))], marker, ms=6,
                                        color=c, ls="none", label=label)
        ax.set(title=f"{program}, {'catalog' if mode == 'catalog' else 'with correlations'}",
               yticks=range(len(events)), yticklabels=events)
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("Depth relative to the collapse (km)")
    fig.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=2, fontsize=10)
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_offsets", offsets)
else:
    e = pd.read_csv(STUDY / "results" / "oracle_events.csv")
    # the double-precision build of GrowClust only
    e = e[e.test.eq("collapse kept") & e.relocated & (e.run.isin(["seis", "original"])
                                                     | (e.run.eq("double-precision original") & e.program.eq("GrowClust")))]
    rows = []
    for (program, mode, run), g in e.groupby(["program", "mode", "run"]):
        g = g.set_index("event_id")
        if COLLAPSE not in g.index:
            continue
        members = g[g.cluster == g.loc[COLLAPSE, "cluster"]]
        rows += [dict(program=program, mode=mode, run=run, event=i.split("/")[-1],
                      relative_depth=(r.depth - g.loc[COLLAPSE, "depth"]) / 1000) for i, r in members.iterrows()]
    save_figure("oracle_offsets", offsets, pd.DataFrame(rows))
