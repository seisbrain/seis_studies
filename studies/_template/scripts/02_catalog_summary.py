# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Catalog summary: counts and magnitudes, and a magnitude-time figure."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]

cat = pd.read_csv(STUDY / "data" / "catalog.csv", parse_dates=["time"])
summary = {"events": len(cat), "mag_min": float(cat.mag.min()), "mag_max": float(cat.mag.max())}
(STUDY / "results" / "catalog_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.plot(cat.time, cat.mag, ".", ms=3)
ax.set(xlabel="time", ylabel="magnitude")
fig.savefig(STUDY / "fig" / "catalog_summary.png", dpi=150)
