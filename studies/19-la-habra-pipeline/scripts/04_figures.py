# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matched relative errors and magnitudes against equality."""

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
folder = STUDY / "fig"


def draw(fig, c):
    ax = fig.axes[0]
    x, y = frame.to_numpy().T
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], ls="--", color=c["reference"])
    ax.scatter(x, y, color=c[color], alpha=0.8)
    ax.set(xlabel=labels[0], ylabel=labels[1], aspect="equal")


for name, color, labels in [
    ("relative", "growclust", ("Hypoinverse error (km)", "GrowClust error (km)")),
    ("magnitudes", "seis", ("SCSN ML", "seis ML")),
]:
    frame = pd.read_csv(folder / f"{name}.csv")
    plotstyle.save(name, draw, folder, figsize=(5, 4.4))
