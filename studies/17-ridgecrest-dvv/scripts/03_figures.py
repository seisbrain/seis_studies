# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Draw the daily series with gaps on unobserved days."""
import json
from pathlib import Path
import sys
import pandas as pd
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
figdir = STUDY / "fig"
plot = json.loads((figdir / "dvv.json").read_text())
daily = pd.DataFrame(plot["daily"])
daily["date"] = pd.to_datetime(daily.date) + pd.Timedelta(hours=12)


def draw(fig, c):
    for ax, (sta, g) in zip(fig.axes, daily.groupby("station")):
        ax.set_title("CI."+sta, loc="left")
        ax.set_ylabel("dv/v (%)")
        for (time, mag), style in zip(plot["events"], (":", "--")):
            ax.axvline(pd.Timestamp(time).tz_localize(None), ls=style, c=c["reference"], lw=1.3,
                       label=f"M{mag:.1f}")
        for method, color, marker in [("mwcs", "muted", "^"), ("wcc", "seisdvv", "s"),
                                      ("stretching", "seis", "o")]:
            s = g[g.method == method].set_index("date").percent.asfreq("D")
            ax.plot(s.index, s, marker=marker, ms=4, lw=1.3, color=c[color],
                    label=method.upper() if method != "stretching" else method)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.55, 1.01))
    ax.set_xlabel("2019 (UTC)")


plotstyle.save("dvv", draw, figdir, figsize=(6.6, 6), nrows=2, sharex=True)
