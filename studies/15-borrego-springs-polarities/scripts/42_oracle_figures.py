# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle's figure: fig/rotations.png with the original HASH v1.2's solutions beside seis's.

The rotation of each preferred solution from SCSN, for seis as the study ran it and for hash_seis on
the same inputs (the first realization of each, results/oracle_mechanisms.csv, written by
scripts/40_oracle_hash.py); fig/oracle_rotations.csv holds the plotted values.

    python -I scripts/42_oracle_figures.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
fig_dir = STUDY / "fig"
RUNS = ("control", "automatic", "automatic_after_warning", "restricted", "restricted_after_warning")

m = pd.read_csv(STUDY / "results/oracle_mechanisms.csv")
rows = []
for run in RUNS:
    g = m[m.run == run]
    for program, column in (("seis", "rotation_scsn"), ("hash", "rotation_scsn_oracle")):
        rows.append(pd.DataFrame(dict(run=run, program=program, event_id=g.event_id,
                                      rotation=g[column])).dropna(subset=["rotation"]))
data = pd.concat(rows, ignore_index=True)
data.to_csv(fig_dir / "oracle_rotations.csv", index=False)


def draw(fig, c):
    for ax, suffix, title in zip(fig.axes, ["", "_after_warning"], ["Catalog uncertainties", "After the warning"]):
        for name, style in (("control", ":"), ("automatic", "-"), ("restricted", "--")):
            run = name if name == "control" else name + suffix
            for program, label in (("seis", "seis"), ("hash", "original")):
                series = data[(data.run == run) & (data.program == program)].rotation
                ax.ecdf(series, color=c[program], ls=style, lw=1.8,
                        label=f"{name.capitalize()}, {label} ({len(series)})")
        ax.axvline(35, color=c["muted"], ls=":", lw=1)
        ax.set(title=title, xlabel="Rotation from SCSN (°)", xlim=(0, 95), ylim=(0, 1.04))
        ax.legend(loc="lower right", fontsize=7.5)
    fig.axes[0].set_ylabel("Fraction of solutions")


plotstyle.save("oracle_rotations", draw, fig_dir, figsize=(6.9, 4.2), ncols=2, sharey=True)
