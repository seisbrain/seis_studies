# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from results/ and data/measured/."""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
from case import BEST, CENTRE, CHAINS, DATA, DAYS, M_LAT, M_LON, MEASURED, OUT, span  # noqa: E402
from figures import THEMES, colour, save_figure  # noqa: E402

BLUE = {"light": "#1f68bc", "dark": "#5894e0"}
SHORT = {"2020-02-09": "9 February 2020", "2019-07-23": "23 July 2019"}


# 1. What part of the operator's events is found, by magnitude ----------------------------------------------------
def sizes():
    t = pd.read_csv(OUT / "by_magnitude.csv").groupby(["way", "magnitude"], sort=False)[["events", "found"]].sum().reset_index()
    return t[t.way.isin([*CHAINS[:2], "published automatic"])]


def draw_sizes(t, theme):
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    names = list(dict.fromkeys(t.magnitude))
    looks = {CHAINS[0]: (THEMES[theme]["muted"], "seis, defaults"), CHAINS[1]: (colour("seis", theme), "seis, records at half speed"),
             "published automatic": (BLUE[theme], "published automatic catalog")}
    for k, (way, (c, label)) in enumerate(looks.items()):
        g = t[t.way == way].set_index("magnitude").loc[names]
        x = np.arange(len(names)) + 0.27 * (k - 1)
        part = 100 * g.found / g.events.clip(lower=1)
        ax.bar(x, part, 0.25, color=c, label=label)
        for a, height, f in zip(x, part, g.found, strict=True):
            ax.text(a, height + 1.5, int(f), ha="center", color=THEMES[theme]["text"])
    n = t[t.way == CHAINS[0]].set_index("magnitude").events
    ax.set_xticks(range(len(names)), [f"{m}\n({n[m]} event{'' if n[m] == 1 else 's'})" for m in names])
    ax.set(xlabel="Magnitude of the operator's event", ylabel="Found (%)", ylim=(0, 135), yticks=range(0, 101, 25))
    ax.legend(frameon=False, loc="upper left", ncols=1)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


# 2. Where they are: shares of the first day's events, as the records have no licence: no single event of ours ----------
STEP = 0.25  # km
FEWEST = 3  # a step of the figure with fewer events is left empty, so that none can be told apart
FRAME = {"east": (-7.0, -4.0), "north": (0.0, 3.0), "depth": (2.5, 7.0)}  # km


def places():
    day = DAYS[0]
    best = pickle.loads((MEASURED / "located" / f"{BEST}.pkl").read_bytes())[day]
    # the operator's events as the paper gives them, under CC0
    theirs = pd.read_csv(DATA / "figshare" / "catalogue_manual.csv", sep=r"\s+", skiprows=1, header=None,
                         names=["day", "time", "latitude", "longitude", "depth", "magnitude", "rms"])
    begin, end = span(day)
    when = pd.to_datetime(theirs.day + " " + theirs.time.str.rstrip("Z"))
    theirs = theirs[(when >= begin) & (when < end)].assign(depth=lambda t: 1000 * t.depth)
    lists = {"operator": theirs, "located": r.origins(best["located"]), "relocated": r.origins(best["relocated"])}
    rows = []
    for of, o in lists.items():
        km = {"east": (o.longitude - CENTRE[1]) * M_LON / 1000, "north": (o.latitude - CENTRE[0]) * M_LAT / 1000,
              "depth": o.depth / 1000}
        for along, (low, high) in FRAME.items():
            edges = np.arange(low, high + STEP / 2, STEP)
            n = np.histogram(km[along], edges)[0]
            share = 100 * np.where(n < FEWEST, 0, n) / len(o)
            rows += [{"of": of, "along": along, "from_km": e, "percent": p} for e, p in zip(edges[:-1], share.round(2), strict=True)]
    return pd.DataFrame(rows)


def draw_places(t, theme):
    looks = {"operator": ("the operator", BLUE[theme], "-"), "located": ("seis, located", colour("seis", theme), ":"),
             "relocated": ("seis, relocated", colour("seis", theme), "-")}
    titles = {"east": "East (km)", "north": "North (km)", "depth": "Depth (km)"}
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.2), sharey=True, layout="constrained")
    for ax, (along, title) in zip(axes, titles.items(), strict=True):
        for of, (label, c, line) in looks.items():
            g = t[(t.of == of) & (t.along == along)]
            ax.stairs(g.percent, np.append(g.from_km, g.from_km.iloc[-1] + STEP), color=c, ls=line, lw=1.8, label=label)
        ax.set(xlabel=title, xlim=FRAME[along])
        ax.grid(True, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set(ylabel="Events (%)", ylim=(0, None))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=3)
    return fig


# 3. The velocity model --------------------------------------------------------------------------------------------
def velocities():
    return pd.read_csv(OUT / "velocity.csv")


def draw_velocities(t, theme):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True, layout="constrained")
    looks = [("published", "", BLUE[theme], "-", 2.4), ("start: Tryggvason et al.", "start", THEMES[theme]["muted"], ":", 1.6),
             ("seis", "seis", colour("seis", theme), "-", 2.0), ("VELEST, same start", "velest", colour("hypodd", theme), "--", 1.6)]
    depth = np.append(t.depth.to_numpy(), 7600.0) / 1000
    for ax, v, title in zip(axes, ("vp", "vs"), ("P velocity", "S velocity"), strict=True):
        for label, column, c, line, width in looks:
            name = f"{v}_{column}" if column else v
            if name in t:
                ax.stairs(t[name] / 1000, depth, orientation="horizontal", baseline=None, color=c, ls=line, lw=width, label=label)
        low, high = (t[f"{v}_seis"] + k * 2 * t[f"{v}_uncertainty"] for k in (-1, 1))
        ax.fill_betweenx(np.repeat(depth, 2)[1:-1], np.repeat(low, 2) / 1000, np.repeat(high, 2) / 1000, color=colour("seis", theme), alpha=0.2, lw=0)
        ax.set(xlabel=f"{title} (km/s)")
        ax.grid(True, lw=0.5)
    axes[0].set(ylim=(7.6, -1), ylabel="Depth below the sea (km)")
    axes[0].legend(frameon=False, loc="lower left")
    return fig


save_figure("by_magnitude", draw_sizes, sizes())
save_figure("places", draw_places, places())
save_figure("velocity", draw_velocities, velocities())
