# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles' figure: fig/activity.png with the catalog of the original programs beside seis's.

The cumulative number of origins through the hour, as fig/activity.csv has them (seis, GaMMA, SCSN),
and the origins of the chain of originals (SeisBench, PyOcto 0.2.2, Hypoinverse 1.41;
results/oracle_catalog.csv, written by scripts/42_oracle_catalog.py); fig/oracle_activity.csv holds
the plotted values.

    python -I scripts/43_oracle_figures.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
fig_dir = STUDY / "fig"
BASE = pd.Timestamp("2019-07-08")

times = pd.read_csv(fig_dir / "activity.csv")
chain = pd.read_csv(STUDY / "results/oracle_catalog.csv", parse_dates=["time"])
chain = pd.DataFrame(dict(catalog="originals", minute=(chain.time - BASE).dt.total_seconds() / 60))
data = pd.concat([times, chain], ignore_index=True)
data.to_csv(fig_dir / "oracle_activity.csv", index=False)


def draw(fig, c):
    ax = fig.axes[0]
    for name, label, color, style in (("GaMMA", "GaMMA", "muted", "-"), ("seis", "seis", "seis", "-"),
                                      ("originals", "the original programs", "hypoinverse", "--"),
                                      ("SCSN", "SCSN", "reference", "-")):
        t = data.minute[data.catalog == name].sort_values()
        ax.step([0, *t, 60], [0, *range(1, len(t) + 1), len(t)], where="post", label=f"{label} ({len(t)})",
                color=c[color], lw=2, ls=style)
    ax.set(xlabel="Minutes after 00:00 UTC", ylabel="Cumulative events", xlim=(0, 60))
    ax.legend()


plotstyle.save("oracle_activity", draw, fig_dir, figsize=(6, 3.8))
