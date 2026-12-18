# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both themes using only the archived plot data."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from obspy.imaging.beachball import beach

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
FIG = STUDY / "fig"


def render(name, draw, n, height, cols=1, **kwargs):
    data = json.loads((FIG / f"{name}.json").read_text())
    plotstyle.save(
        name,
        lambda fig, c: draw(fig, c, data),
        FIG,
        nrows=n,
        ncols=cols,
        figsize=(6.6, height),
        **kwargs,
    )


def catalog(fig, c, d):
    a, b, e, f = fig.axes
    a.semilogy(d["bins"][:-1], d["h"], "o", ms=4, color=c["muted"], label="Incremental")
    a.semilogy(d["bins"], d["cum"], color=c["seis"], label="Cumulative")
    mc = d["mc"]
    x = np.linspace(mc, 4.5)
    a.plot(
        x,
        d["nb"] * 10 ** (-d["b"] * (x - mc)),
        ls="--",
        color=c["reference"],
        label=f"b = {d['b']:.2f} ± {d['db']:.2f}",
    )
    a.axvline(mc, color=c["hypoinverse"], label=f"Mc = {mc}")
    a.set(xlabel="ComCat ML", ylabel="Events")
    a.legend()
    dates = pd.to_datetime(d["dates"], format="mixed", utc=True)
    b.scatter(dates, d["mag"], s=4, color=c["muted"])
    twin = b.twinx()
    twin.grid(False)
    twin.plot(sorted(dates), np.arange(len(dates)) + 1, color=c["seis"])
    twin.set_ylabel("Cumulative count", color=c["seis"])
    b.set_ylabel("Magnitude")
    e.plot(pd.to_datetime(d["days"]), d["count"], color=c["seis"], lw=0.85)
    e.axhline(d["threshold"], color=c["reference"], ls="--", label="Burst threshold")
    e.set_ylabel(f"Events per day (M ≥ {mc})")
    e.legend()
    for ax in (b, e):
        loc = mdates.AutoDateLocator(maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    f.hist(
        d["depth"],
        bins=np.arange(-1, 18, 0.5),
        orientation="horizontal",
        color=c["muted"],
    )
    f.invert_yaxis()
    f.set(xlabel="Events", ylabel="ComCat depth (km)")


def comparison(fig, c, d):
    a, b, f = fig.axes
    absolute = "hypo" in d
    unit = "km" if absolute else "m"
    name = "Hypoinverse − SCSN" if absolute else "HypoDD − GrowClust"
    key = "hypoinverse" if absolute else "hypodd"
    for ax, k, label, bins in [
        (a, "horizontal", "Epicentre separation", 50),
        (b, "vertical", "Depth difference", 60),
    ]:
        ax.hist(d[k], bins=bins, color=c[key])
        ax.set(xlabel=f"{label} ({unit})", title=name, ylabel="Events")
    if absolute:
        for field, label, key in [
            ("scsn", "SCSN", "reference"),
            ("hypo", "Hypoinverse", "hypoinverse"),
        ]:
            f.hist(
                d[field],
                bins=np.arange(-2, 18, 0.5),
                orientation="horizontal",
                histtype="step",
                lw=1.6,
                label=label,
                color=c[key],
            )
        f.set(xlabel="Events", ylabel="Depth (km)")
        f.invert_yaxis()
    else:
        for field, label, key in [
            ("east", "Horizontal", "growclust"),
            ("depth", "Depth", "reference"),
        ]:
            f.hist(
                pd.Series(d[field], dtype=float).dropna(),
                bins=50,
                histtype="step",
                lw=1.5,
                color=c[key],
                label=label,
            )
        f.set(xlabel="GrowClust bootstrap MAD (m)", ylabel="Events")
    f.legend()


def geology(ax, c, d):
    for x, y, historical in d["faults"]:
        ax.plot(
            x,
            y,
            color=c["seis" if historical else "muted"],
            lw=0.65 if historical else 0.45,
            zorder=1,
        )
    for x, y in d["ruptures"]:
        ax.plot(x, y, color=c["seis"], lw=1.5, zorder=2)


def overview(fig, c, d):
    a = fig.axes[0]
    geology(a, c, d)
    a.scatter(*np.array(d["wide"]).T, s=1, c=c["fill"], label="Wider catalog")
    x, y, m, z = np.array(d["events"]).T
    sc = a.scatter(
        x,
        y,
        c=z,
        s=2 + 3 * np.maximum(m, 0) ** 2,
        cmap=c["cmap"] + "_r",
        vmin=0,
        vmax=12,
        zorder=3,
    )
    a.scatter(
        -117.37, 35.76, marker="*", s=130, color=c["seis"], label="Trona", zorder=4
    )
    offsets = {
        "CA09": (-32, 0),
        "Q0072": (-43, -9),
        "5419": (-32, 8),
        "TOW2": (-30, 2),
        "WVP2": (-33, -4),
        "GSC": (-25, -8),
        "WRC2": (-39, -18),
        "B918": (9, -12),
        "WCS2": (-25, 10),
        "JRC2": (-27, -2),
    }
    for i, (x0, y0, sta) in enumerate(d["stations"]):
        a.scatter(
            x0,
            y0,
            marker="^",
            s=18,
            color=c["reference"],
            zorder=4,
            label="Stations" if not i else None,
        )
        if -118.1 < x0 < -116.8 and 35.2 < y0 < 36.3:
            a.annotate(
                sta,
                (x0, y0),
                fontsize=9,
                xytext=offsets.get(sta, (2, 2)),
                textcoords="offset points",
                zorder=5,
            )
    for i, shift in zip(
        np.argsort(m)[-5:], [(16, -16), (16, 0), (20, 13), (8, 33), (16, 16)]
    ):
        a.annotate(
            f"M{m[i]:.2f}",
            (x[i], y[i]),
            xytext=shift,
            arrowprops=dict(arrowstyle="-", color=c["muted"], lw=0.7),
            textcoords="offset points",
            color=c["seis"],
            zorder=5,
        )
    for name, p in [
        ("Garlock fault", (-117.55, 35.47)),
        ("Panamint Valley", (-117.28, 36.12)),
        ("Ridgecrest", (-117.86, 35.56)),
    ]:
        a.annotate(name, p, style="italic", fontsize=10)
    a.plot(
        [-117.72, -117.04, -117.04, -117.72, -117.72],
        [35.49, 35.49, 36.03, 36.03, 35.49],
        "--",
        lw=1,
        color=c["hypoinverse"],
    )
    a.set(
        xlim=(-118.1, -116.8),
        ylim=(35.2, 36.3),
        xlabel="Longitude (°)",
        ylabel="Latitude (°)",
        aspect=1 / np.cos(np.radians(35.76)),
        title="Trona · earthquakes and the 2019 ruptures",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.colorbar(
        sc, ax=a, label="ComCat depth (km)", orientation="horizontal", shrink=0.8
    )


def district(a, c, d, title):
    geology(a, c, d)
    a.scatter(0, 0, marker="*", s=120, color=c["seis"], zorder=5)
    a.set(
        xlim=(-33, 28),
        ylim=(-30, 30),
        aspect="equal",
        xlabel="East of Trona (km)",
        ylabel="North of Trona (km)",
        title=title,
    )


def maps(fig, c, d):
    for a, (title, (x, y, z)) in zip(list(fig.axes), d["maps"].items()):
        district(a, c, d, f"{title} · {len(z)} events")
        sc = a.scatter(x, y, s=3, c=z, cmap=c["cmap"] + "_r", vmin=0, vmax=12, zorder=3)
        a.plot(*np.array(d["profile"]).T, ls="--", color=c["reference"], lw=1, zorder=4)
        for label, p in zip(("A", "A′"), d["profile"]):
            a.annotate(label, p, color=c["reference"], weight="bold", zorder=5)
        fig.colorbar(sc, ax=a, label="Depth (km)", shrink=0.8)


def sections(fig, c, d):
    for j, (name, series) in enumerate(d["series"].items()):
        if "positions" in d:
            for i, ((x, z), p) in enumerate(zip(series, d["positions"])):
                a = fig.axes[2 * i + j]
                a.scatter(x, z, s=6, alpha=0.75, color=c[name.lower()])
                a.set(
                    title=f"{name} · {p:+d} km",
                    xlim=(-8, 8),
                    ylim=(14, -1),
                    aspect="equal",
                )
                if not j:
                    a.set_ylabel("Depth (km)")
                if i == 4:
                    a.set_xlabel("Across (km), SW positive")
        else:
            a = fig.axes[j]
            a.scatter(*series, s=5, alpha=0.75, color=c[name.split()[0].lower()])
            a.set(title=name, xlim=(-28, 28), ylim=(14, -1), ylabel="Depth (km)")
            if j == 2:
                a.set_xlabel("From NW to SE along A–A′ (km)")


def families(fig, c, d):
    colors = ["seis", "hypoinverse", "nonlinloc", "hypodd", "obspy", "growclust"]
    for a, key, title in zip(
        fig.axes, ["before", "after"], ["At SCSN P picks", "After alignment"]
    ):
        for t, x, k in d[key]:
            col = colors[d["big"].index(k)] if k in d["big"] else "muted"
            a.plot(t, x, color=c[col], lw=0.65)
        a.set(title=title, xlabel="Time from reference (s)", xlim=(-0.5, 3), yticks=[])
    fig.axes[0].set_ylabel("SLA HHZ · events ordered by family")


def kagan(fig, c, d):
    for a, (angles, q), title in zip(
        fig.axes,
        d["series"],
        [
            "Network picks vs SCSN",
            "Waveform picks vs SCSN",
            "Waveform vs network picks",
        ],
    ):
        x = np.array(angles)
        a.hist(
            [x[np.isin(q, list(group))] for group in ["AB", "C", "D"]],
            bins=np.arange(0, 125, 5),
            stacked=True,
            color=[c["hash"], c["seis"], c["muted"]],
            label=["A–B", "C", "D"],
        )
        a.axvline(np.median(x), color=c["reference"], ls="--")
        a.set(
            title=f"{title} · n = {len(x)}, median {np.median(x):.0f}°",
            xlabel="Kagan angle (°)",
            ylabel="Mechanisms",
        )
        a.legend()


def mechanisms(fig, c, d):
    a = fig.axes[0]
    district(a, c, d, f"HASH · {len(d['points'])} A–C solutions on GrowClust locations")
    for style, key in [
        ("reverse", "seis"),
        ("normal", "hash"),
        ("strike-slip", "nonlinloc"),
    ]:
        a.scatter([], [], color=c[key], label=style)
        for x, y, s, dip, r, kind in d["points"]:
            if kind == style:
                a.add_collection(
                    beach(
                        (s, dip, r),
                        xy=(x, y),
                        width=1.5,
                        linewidth=0.5,
                        facecolor=c[key],
                        edgecolor=c["reference"],
                        bgcolor=c["fill"],
                        zorder=4,
                    )
                )
    a.legend(loc="lower right")


def axes(fig, c, d):
    for a, az, name in zip(fig.axes, d["azimuths"], ["P axes", "T axes"]):
        x = np.array(az) % 180
        a.hist(np.radians(np.r_[x, x + 180]), bins=36, color=c["hash"])
        a.set_theta_zero_location("N")
        a.set_theta_direction(-1)
        a.set_title(name)


def magnitudes(fig, c, d):
    a, b, f = fig.axes
    for ax, key in [(a, "ml"), (b, "mw")]:
        ax.scatter(*d[key], s=7, alpha=0.55, color=c["seis"])
        ax.plot([0, 4], [0, 4], ls="--", color=c["reference"])
    a.set(
        title=f"Median offset {d['diff']:+.2f}",
        xlabel="SCSN magnitude",
        ylabel="Wood–Anderson ML",
    )
    x = np.linspace(0.8, 3.8)
    b.plot(x, np.polyval(d["fit"], x), color=c["hypoinverse"])
    b.set(
        title=f"Mw = {d['fit'][0]:.2f} M + {d['fit'][1]:.2f}",
        xlabel="SCSN magnitude",
        ylabel="Spectral Mw",
    )
    m0, fc, stress = d["corner"]
    sc = f.scatter(m0, fc, c=stress, s=8, cmap=c["cmap"])
    for s in (0.1, 1, 10, 100):
        m = np.logspace(10, 15)
        y = 0.3724 * 3640 / (7 * m / (16 * s * 1e6)) ** (1 / 3)
        f.loglog(m, y, ls=":", color=c["muted"])
        f.annotate(f"{s} MPa", (m[-1], y[-1]), fontsize=10)
    f.set(xlabel="Moment (N m)", ylabel="Corner frequency (Hz)", xlim=(5e9, 1e16))
    fig.colorbar(sc, ax=f, label="log₁₀ stress drop (Pa)")


render("catalog_summary", catalog, 4, 12)
render("overview_map", overview, 1, 8)
render("hypo_vs_scsn", comparison, 3, 9)
render("relocation_maps", maps, 3, 15)
render("section_along", sections, 3, 8)
render("sections_across", sections, 5, 15, 2)
render("relocator_comparison", comparison, 3, 9)
render("swarm_cluster_SLA", families, 1, 9, 2)
render("mechanism_kagan", kagan, 3, 9)
render("mechanism_map", mechanisms, 1, 6.6)
render("mechanism_axes", axes, 1, 3.8, 2, subplot_kw={"projection": "polar"})
render("magnitudes_source", magnitudes, 3, 10)
