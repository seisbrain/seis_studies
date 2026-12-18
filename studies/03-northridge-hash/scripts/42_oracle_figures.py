# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: rotations from the original's bundled outputs, of seis and of the original
HASH v1.2 on the same files (its sample drivers, built with -O3 and with -O0).

    python -I scripts/42_oracle_figures.py            (from results/oracle_example*.csv)
    python -I scripts/42_oracle_figures.py --redraw   (from fig/oracle_rotations.csv only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RUNS = {"1": "Example 1, measured rays", "2": "Example 2, modelled rays", "3": "Example 3, with S/P",
        "2_all": "Example 2, five models", "3_all": "Example 3, five models"}


def draw(data, theme):
    fig, axes = plt.subplots(3, 2, figsize=(6.4, 7.4), sharex=True, sharey=True, layout="constrained")
    t = THEMES[theme]
    for ax, (run, title) in zip(axes.flat, RUNS.items()):
        g = data[data.run.astype(str) == run]
        ax.axhline(g.limit.iloc[0], color=t["muted"], ls="--", lw=1)
        for program, marker, face, label in (("hash", "s", "none", "original HASH v1.2, -O3"),
                                             ("hash_O0", "x", None, "original HASH v1.2, -O0"),
                                             ("seis", "o", None, "seis")):
            p = g[g.program == program]
            c = colour(program.removesuffix("_O0"), theme)
            ax.plot(p["rank"], p.rotation, marker, ms=4.5, mfc=face or c, mec=c, mew=1.1, ls="none", label=label)
        ax.set(title=title, ylim=(-1, 39), xticks=[1, 8, 16, 24])
        ax.grid(True, lw=.5)
        ax.set_axisbelow(True)
    axes[1, 1].tick_params(labelbottom=True)  # the panel above the legend ends its column
    legend = axes.flat[-1]
    legend.axis("off")
    legend.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.supxlabel("Rank by rotation, per program")
    fig.supylabel("Kagan angle from the bundled output (°)")
    return fig


if "--redraw" in sys.argv:
    draw_figure("oracle_rotations", draw)
else:
    rows = []
    for run in RUNS:
        df = pd.read_csv(STUDY / "results" / f"oracle_example{run}.csv")
        for program, column in (("seis", "seis_bundled"), ("hash", "original_bundled"),
                                ("hash_O0", "original_O0_bundled")):
            rot = np.sort(df[column].to_numpy())
            rows.append(pd.DataFrame(dict(run=run, program=program, rank=np.arange(1, len(rot) + 1),
                                          rotation=rot, limit=25 if run == "1" else 35)))
    save_figure("oracle_rotations", draw, pd.concat(rows, ignore_index=True))
