# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render the published plot data in both site themes."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
fig_dir = STUDY / "fig"

data = pd.read_csv(fig_dir / "corners.csv")


def draw(fig, c):
    for ax, (event, g) in zip(fig.axes, data.groupby("event")):
        for i, row in enumerate(g.itertuples()):
            ax.plot(
                [row.low, row.high],
                [i, i],
                color=c["muted"],
                lw=2,
                marker="|",
                ms=12,
                mew=2,
            )
            ax.scatter(row.fc, i, color=c["seis"], s=40, zorder=3)
            ax.text(
                row.fc,
                i - 0.16,
                f"{row.fc:.2f}",
                ha="center",
                va="bottom",
                color=c["fg"],
            )
        ax.set(
            title=str(event),
            yticks=[0, 1],
            yticklabels=["S", "P"],
            ylim=(1.5, -0.6),
            xlim=(0, max(15, g.fc.max() + 1)),
            xlabel="Corner (Hz)",
        )


plotstyle.save("corners", draw, fig_dir, figsize=(6.6, 3.1), ncols=2, sharey=True)

published = pd.read_csv(fig_dir / "published_s.csv")


def draw_published(fig, c):
    ax = fig.axes[0]
    for i, row in enumerate(published.itertuples()):
        ax.plot(
            [row.low, row.high],
            [i, i],
            color=c["muted"],
            lw=2,
            marker="|",
            ms=14,
            mew=2,
        )
    for field, label, color, marker in [
        ("fc", "seis", "seis", "o"),
        ("sspec", "Published SSPEC", "sourcespec", "D"),
        ("spar", "Published SPAR", "reference", "^"),
    ]:
        ax.scatter(
            published[field],
            range(len(published)),
            label=label,
            marker=marker,
            color=c[color],
            s=55,
            zorder=3,
        )
        for i, value in enumerate(published[field]):
            ax.text(
                value, i - 0.13, f"{value:.2f}", ha="center", va="bottom", color=c["fg"]
            )
    ax.set(
        yticks=range(len(published)),
        yticklabels=published.event.astype(str),
        ylim=(1.48, -0.9),
        xlim=(2, 5.75),
        xlabel="S corner frequency (Hz)",
    )
    ax.legend(
        loc="upper center", ncols=3, handletextpad=0.2, columnspacing=0.7, frameon=False
    )


plotstyle.save("published_s", draw_published, fig_dir, figsize=(6.6, 3.3))

stations = pd.read_csv(fig_dir / "stations.csv")


def draw_stations(fig, c):
    for ax, (event, g) in zip(fig.axes, stations.groupby("event_id")):
        labels = g.instrument.str.split(".").str[1]
        for i, row in enumerate(g.itertuples()):
            ax.plot(
                [row.fc_seis, row.fc_sourcespec],
                [i - 0.11, i + 0.11],
                color=c["muted"],
                lw=1,
            )
        for field, color, dy, marker, label in [
            ("fc_seis", "seis", -0.11, "o", "seis"),
            ("fc_sourcespec", "sourcespec", 0.11, "D", "SourceSpec"),
        ]:
            ax.scatter(
                g[field],
                [i + dy for i in range(len(g))],
                color=c[color],
                s=32,
                marker=marker,
                label=label,
                zorder=3,
            )
        ax.set(
            title=str(event),
            yticks=range(len(g)),
            yticklabels=labels,
            ylim=(len(g) - 0.4, -0.6),
            xscale="log",
            xlim=(0.9, 26),
            xlabel="S corner (Hz)",
        )
        ax.set_xticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
        ax.minorticks_off()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="outside upper center", frameon=False)


plotstyle.save(
    "stations", draw_stations, fig_dir, figsize=(6.6, 4.8), ncols=2, sharey=True
)
