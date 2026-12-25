# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from results/ and the stations' places. `--redraw` draws them again from fig/*.csv."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from figures import THEMES, colour, draw_figure, save_figure  # noqa: E402
from published import FEWEST  # noqa: E402
from utah import DATA, MEASURED, MINE, OUT, PERIODS, STATIONS  # noqa: E402

UTAH = [(42, -114.05), (42, -111.05), (41, -111.05), (41, -109.05), (37, -109.05), (37, -114.05), (42, -114.05)]


def other(theme):
    """The colour of the published values."""
    return colour("scipy", theme)


def plain(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def period_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(PERIODS, [f"{p:g}" for p in PERIODS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("period (s)")


def stations_map(data, theme):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(6.4, 6.2), layout="constrained")
    ax.plot([lon for _, lon in UTAH], [lat for lat, _ in UTAH], color=t["muted"], lw=1)
    ax.text(-113.95, 37.08, "Utah", color=t["muted"])
    paths = data["paths"]
    ax.plot(paths[["lon_a", "lon_b"]].T.to_numpy(), paths[["lat_a", "lat_b"]].T.to_numpy(),
            color=colour("seis", theme), lw=0.5, alpha=0.35)
    s = data["stations"]
    ax.plot(s.longitude, s.latitude, "^", ms=8, color=t["text"], mec=t["surface"])
    for row in s.itertuples():
        west = row.station == "US.DUG"  # O15A is close
        ax.annotate(row.station.split(".")[1], (row.longitude, row.latitude), (-7, -4) if west else (0, 7),
                    textcoords="offset points", ha="right" if west else "center")
    ax.plot(MINE[1], MINE[0], "*", ms=15, color=other(theme), mec=t["surface"], zorder=5)
    ax.annotate("mine", (MINE[1], MINE[0]), (8, -12), textcoords="offset points", color=other(theme))
    ax.set_aspect(1 / np.cos(np.radians(39.5)))
    ax.set(xlabel="longitude (°)", ylabel="latitude (°)", xlim=(-114.4, -108.6), ylim=(36.8, 42.4))
    plain(ax)
    return fig


def by_period(d, theme):
    t = THEMES[theme]
    fig, (ax, low) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True, layout="constrained", height_ratios=[3, 2])
    ax.axhspan(-1, 1, color=t["grid"], alpha=0.6, lw=0, label="published error, 1 %")
    x = d.period.to_numpy()
    enough = d.n_settled >= FEWEST
    for shift, middle, half, name, mark, c, on in (
        (0.975, d["median"], d.scatter, "seis minus published", "o", colour("seis", theme), enough),
        (1.025, d.halves_median, d.halves_scatter, "published: summer minus winter", "s", other(theme), d.n_halves >= FEWEST),
    ):
        ax.errorbar(shift * x[on], middle[on], half[on], fmt=mark, ms=6, lw=1.8, capsize=3, color=c, label=name)
    ax.axhline(0, color=t["muted"], lw=0.8)
    ax.set_ylabel("difference in phase velocity (%)")
    ax.legend(loc="upper left", ncols=2, frameon=False)
    ax.set_ylim(-2, 2.7)
    width = 0.05
    for shift, n, name, style in (
        (1 - width, d.n_published, "published", dict(color=other(theme))),
        (1, d.n_measured, "seis gives a velocity", dict(facecolor="none", edgecolor=colour("seis", theme), lw=1.4)),
        (1 + width, d.n_settled, "and is sure of its cycles", dict(color=colour("seis", theme))),
    ):
        low.bar(shift * x, n, width=width * x, label=name, **style)
    low.set_ylabel("pairs")
    low.legend(frameon=False)
    period_axis(low)
    for a in (ax, low):
        plain(a)
    return fig


def by_length(d, theme):
    fig, (ax, share) = plt.subplots(1, 2, figsize=(7.6, 3.6), layout="constrained")
    looks = {"8 to 20 s": ("o", "-"), "25 to 40 s": ("s", "--"), "5 and 6 s": ("^", ":")}
    for (band, (mark, line)), c in zip(looks.items(), (colour("seis", theme), other(theme), colour("nonlinloc", theme)), strict=True):
        rows = d[d.band == band]
        ax.plot(rows.n_months, rows.scatter, mark + line, color=c, label=band)
        share.plot(rows.n_months, 100 * rows.share_measured, mark + line, color=c, label=band)
    ax.set_ylabel("scatter against the published (%)")
    share.set_ylabel("published values that seis\ngives and is sure of (%)")
    ax.legend(frameon=False)
    for a in (ax, share):
        a.set_ylim(0, None)
        a.set_xticks([1, 3, 6, 12])
        a.set_xlabel("months in the stack")
        plain(a)
    return fig


def profile(data, theme):
    t = THEMES[theme]
    fig, (ax, curve) = plt.subplots(1, 2, figsize=(7.6, 4.6), layout="constrained")
    for of, c, line, z in (("published", other(theme), "--", 3), ("seis", colour("seis", theme), "-", 2)):
        p = data["profiles"][data["profiles"].of == of]
        for start, rows in p.groupby("start", sort=False):
            edges = np.append(rows.depth_min, 60_000.0) / 1000
            first = start == "Song et al."
            v = np.append(rows.vs, rows.vs.iloc[-1]) / 1000
            ax.step(v, edges, where="pre", color=c, ls=line, lw=2 if first else 1, zorder=z, label=of if first else None)
            if first and of == "seis":
                e = np.append(rows.vs_uncertainty, rows.vs_uncertainty.iloc[-1]) / 1000
                ax.fill_betweenx(edges, v - e, v + e, step="post", color=c, alpha=0.2, lw=0)
        m = data["curves"][(data["curves"].of == of) & (data["curves"].start == "Song et al.")]
        curve.errorbar(m.period, m.velocity / 1000, m.uncertainty / 1000, fmt="o" if of == "seis" else "s", ms=5,
                       color=c, mfc=c if of == "seis" else "none", label=of)
        curve.plot(m.period, m.predicted / 1000, color=c, ls=line, lw=1.2)
    ax.set(xlabel="S velocity (km/s)", ylabel="depth (km)", ylim=(60, 0))
    curve.set_ylabel("mean phase velocity (km/s)")
    period_axis(curve)
    curve.set_xticks([5, 8, 12, 20, 30, 40], ["5", "8", "12", "20", "30", "40"])
    ax.legend(frameon=False)
    curve.legend(frameon=False)
    ax.grid(color=t["grid"])
    for a in (ax, curve):
        plain(a)
    return fig


FIGURES = {"map": stations_map, "by_period": by_period, "by_length": by_length, "profile": profile}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    sys.exit()

import seis  # noqa: E402

places = seis.read_inventory(DATA / "stations.xml").channels
places = places.assign(station=places.network + "." + places.station).drop_duplicates("station").set_index("station")
places = places.loc[STATIONS, ["latitude", "longitude"]]
velocities = pd.read_csv(MEASURED / "velocities.csv").query("run == 'defaults' and velocity_type == 'phase' and cycles_settled")
ends = velocities.pair.drop_duplicates().str.split("-", expand=True)
paths = pd.DataFrame({
    f"{name}_{end}": places[column].loc[ends[i]].to_numpy()
    for i, end in enumerate("ab") for name, column in (("lat", "latitude"), ("lon", "longitude"))
})
save_figure("map", stations_map, {"stations": places.reset_index(), "paths": paths.round(4)})
save_figure("by_period", by_period, pd.read_csv(OUT / "by_period.csv").query("run == 'defaults'"))
save_figure("by_length", by_length, pd.read_csv(OUT / "by_length.csv").query("band != 'all'"))
save_figure("profile", profile, {
    "profiles": pd.read_csv(OUT / "profiles.csv")[["of", "start", "depth_min", "vs", "vs_uncertainty"]],
    "curves": pd.read_csv(OUT / "mean_curves.csv"),
})
