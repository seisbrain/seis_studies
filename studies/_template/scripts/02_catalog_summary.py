# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog summary: counts and magnitudes, and a magnitude-time figure.

    python -I scripts/02_catalog_summary.py            # from data/
    python -I scripts/02_catalog_summary.py --redraw   # the figure only, from fig/*.csv
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from figures import draw_figure, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]


def draw(data, theme):
    """Magnitude against time, from the figure's data alone."""
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.plot(pd.to_datetime(data.time, format="ISO8601"), data.mag, ".", ms=3)
    ax.set(xlabel="time", ylabel="magnitude")
    return fig


if "--redraw" in sys.argv:  # a presentation fix: no raw data needed
    draw_figure("catalog_summary", draw)
    raise SystemExit

cat = pd.read_csv(STUDY / "data" / "catalog.csv", parse_dates=["time"])
summary = {"events": len(cat), "mag_min": float(cat.mag.min()), "mag_max": float(cat.mag.max())}
(STUDY / "results" / "catalog_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
save_figure("catalog_summary", draw, cat[["time", "mag"]])
