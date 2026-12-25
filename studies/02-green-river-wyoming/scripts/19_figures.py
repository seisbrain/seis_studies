# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Render both themes using only the archived plot data."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle

STUDY = Path(__file__).resolve().parents[1]
FIG = STUDY / "fig"


def render(name, draw, n, height):
    data = json.loads((FIG / f"{name}.json").read_text())
    plotstyle.save(
        name, lambda fig, c: draw(fig, c, data), FIG, nrows=n, figsize=(6.6, height)
    )


def catalog(fig, c, d):
    a, b, e, f = fig.axes
    events = pd.DataFrame(d["data"])
    events["time"] = pd.to_datetime(d["times"], format="mixed")
    for (name, g), m, key in zip(
        events.groupby("type"), "ox*s", ["hypoinverse", "muted", "seis", "nonlinloc"]
    ):
        a.scatter(
            g.time,
            g.mag,
            marker=m,
            color=c[key],
            s=58 if m == "*" else 18,
            label=f"{name} ({len(g)})",
        )
    a.axvline(
        pd.Timestamp(d["start"]), color=c["reference"], ls=":", label="GAWY installed"
    )
    a.set(ylabel="ComCat magnitude", title="Green River district")
    a.legend(ncol=2, loc="upper left")
    a.set_ylim(top=6.9)
    for (m, z, s), key, name in zip(
        d["groups"], ["hypoinverse", "seis"], ["All", "Since Aug 2018"]
    ):
        mc = s["mc_maxc_plus_0.2"]
        b.semilogy(
            sorted(m, reverse=True),
            np.arange(1, len(m) + 1),
            ".",
            color=c[key],
            label=f"{name}, b = {s['b']} ± {s['b_err']}, Mc = {mc:.1f}",
        )
        b.axvline(mc, color=c[key], ls="--")
        x = np.linspace(mc, max(m))
        b.plot(x, s["n_above"] * 10 ** (-s["b"] * (x - mc)), color=c[key])
        f.hist(z, bins=np.arange(-4, 62), color=c[key], alpha=0.8, label=name)
    b.set(xlabel="Magnitude", ylabel="Events ≥ M", title="Earthquakes and collapses")
    b.legend(loc="lower left")
    for years, key, name in [
        (d["annual"], "hypoinverse", "All"),
        (d["little"], "seis", "Little America"),
    ]:
        e.bar(*np.unique(years, return_counts=True), color=c[key], label=name)
    e.set(xlabel="Year", ylabel="Events per year")
    e.legend()
    f.axvline(-1.5, color=c["reference"], ls="--", label="Trona bed")
    f.set(xlabel="ComCat depth below sea level (km)", ylabel="Events")
    f.legend()


def map_axis(ax, lon, lat, title):
    ax.set(
        xlim=lon,
        ylim=lat,
        aspect=1 / np.cos(np.radians(41.6)),
        title=title,
        xlabel="Longitude (°)",
        ylabel="Latitude (°)",
    )
    ax.ticklabel_format(useOffset=False)
    ax.locator_params(axis="x", nbins=5)


def mines(ax, d, c):
    for x, y, name in d["mines"]:
        ax.scatter(
            x,
            y,
            marker="s",
            facecolors="none",
            edgecolor=c["reference"],
            s=52,
            zorder=6,
        )
        ax.annotate(
            name.replace("Sisecam ", "")
            .replace("WE Soda ", "")
            .replace("American Soda (Solvay)", "Solvay")
            .replace("Tata Chemicals", "Tata"),
            (x, y),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=10,
        )


def overview(fig, c, d):
    a, b = fig.axes
    for group, key, lab in [
        ("stations", "muted", "Regional stations"),
        ("local", "seis", "Local UU"),
    ]:
        x, y, _, _ = zip(*d[group])
        a.scatter(x, y, marker="^", color=c[key], label=lab)
    for x, y, net, sta in d["stations"]:
        if sta in (
            "BW06",
            "PCCW",
            "RDMU",
            "BMUT",
            "AHID",
            "HWUT",
            "MOFF",
            "LHUT",
            "MCU",
        ):
            a.annotate(
                sta, (x, y), xytext=(2, 4), textcoords="offset points", fontsize=10
            )
    x, y = d["box"]["lon"], d["box"]["lat"]
    a.plot(
        [x[0], x[1], x[1], x[0], x[0]],
        [y[0], y[0], y[1], y[1], y[0]],
        color=c["reference"],
    )
    for r in (1, 1.65):
        th = np.linspace(0, 2 * np.pi, 200)
        a.plot(
            -109.8 + r * np.sin(th) / np.cos(np.radians(41.6)),
            41.6 + r * np.cos(th),
            ls=":",
            color=c["reference"],
        )
        a.text(-109.8, 41.63 + r, f"{r}°")
    map_axis(a, (-112.3, -107.3), (39.8, 43.4), "Stations and waveform coverage")
    a.legend(loc="lower right")
    keys = {
        "Big Island": "nonlinloc",
        "WESTVACO": "hypoinverse",
        "GRANGER": "hypodd",
        "SOLVAY SODA ASH JOINT VENTURE": "seis",
        "Solvay Soda Ash Joint Venture": "seis",
        "TATA CHEMICALS (SODA ASH) PARTNERS": "obspy",
    }
    for permit, name, company, rings in d["permits"]:
        key = keys.get(name, keys.get(company))
        if key:
            for r in rings:
                b.fill(*np.array(r).T, color=c[key], alpha=0.14)
                b.plot(*np.array(r).T, color=c[key], lw=1)
    x, y, m, year, _ = zip(*d["events"])
    sc = b.scatter(
        x,
        y,
        c=year,
        s=8 + 6 * (np.array(m) - 1) ** 2,
        cmap=c["cmap"],
        edgecolors=c["reference"],
        lw=0.4,
    )
    fig.colorbar(sc, ax=b, label="Year", shrink=0.75)
    b.scatter(
        *np.array(d["blasts"]).T, marker="x", color=c["reference"], label="Explosion"
    )
    for x, y, m, yr, id_ in d["events"]:
        if id_ in ("uu50109970", "uu50194715"):
            b.scatter(
                x, y, marker="*", color=c["seis"], s=175, edgecolors=c["reference"]
            )
            b.annotate(
                f"{yr} M{m:.1f}",
                (x, y),
                xytext=((-85 if yr == 1995 else 4), -16),
                textcoords="offset points",
            )
    mines(b, d, c)
    for x, y, _, sta in d["local"]:
        b.scatter(x, y, marker="^", color=c["seis"])
        b.annotate(
            sta, (x, y), xytext=(4, -12), textcoords="offset points", fontsize=10
        )
    b.annotate(
        "Little America",
        (-109.86, 41.545),
        xytext=(-85, -6),
        textcoords="offset points",
    )
    map_axis(
        b,
        (-110.12, -109.45),
        (41.36, 41.84),
        "Events by year, mine sites (□) and WDEQ permits",
    )
    b.legend(loc="lower left")


def depth(fig, c, d):
    a, b, f = fig.axes
    for (z, l, m, h, n), key, title in zip(
        d["scan"], ["muted", "hypoinverse"], ["Elevation only", "Station terms"]
    ):
        a.fill_betweenx(z, l, h, color=c[key], alpha=0.22)
        a.plot(m, z, "o-", color=c[key], label=f"{title} ({n})")
    a.axhline(0.48, color=c["reference"], ls="--", label="Trona bed")
    a.invert_yaxis()
    a.set(
        xlim=(0, 0.35),
        xlabel="RMS above best fixed depth (s)",
        ylabel="Fixed depth (km)",
        title="Hypoinverse depth scan",
    )
    a.legend()
    b.stairs(
        d["hist"], d["bins"], fill=True, color=c["fill"], label="NonLinLoc samples"
    )
    for z, label, key in zip(
        d["depths"],
        ["NonLinLoc peak", "Hypoinverse", "UUSS"],
        ["nonlinloc", "hypoinverse", "reference"],
    ):
        z = np.array(z)
        shown = z[z <= 12]
        b.hist(
            shown,
            bins=np.arange(-2, 12.25, 0.25),
            histtype="step",
            density=True,
            color=c[key],
            label=f"{label} ({len(shown)} of {len(z)})",
        )
    b.axvline(0, color=c["muted"])
    b.axvline(0.48, color=c["reference"], ls="--")
    b.set(xlim=(-2, 12), xlabel="Depth below surface (km)", ylabel="Density")
    b.legend()
    low, mid, high = np.array(d["quantiles"]).T
    f.errorbar(
        np.arange(len(mid)),
        mid,
        yerr=[mid - low, high - mid],
        fmt="o",
        ms=3,
        color=c["nonlinloc"],
    )
    f.axhline(0, color=c["muted"])
    f.axhline(0.48, color=c["reference"], ls="--")
    f.invert_yaxis()
    f.set(
        xlabel="Event in order of median depth",
        ylabel="Depth (km)",
        title="NonLinLoc depth, median and 16–84%",
    )


def locations(fig, c, d):
    for i, ax in enumerate(fig.axes):
        for r in d["rings"]:
            ax.plot(*np.array(r).T, color=c["muted"], lw=0.7)
        data = np.asarray(d["little" if i else "events"], float)
        if i:
            ax.scatter(*d["pdf"], s=0.4, color=c["fill"], label="PDF samples")
            map_axis(ax, (-109.95, -109.80), (41.52, 41.62), "Little America")
        else:
            for y, x, v, u, *_ in data:
                ax.plot([x, u], [y, v], c=c["muted"], lw=0.6)
            mines(ax, d, c)
            map_axis(
                ax, (-110.06, -109.6), (41.42, 41.8), "Epicentres since August 2018"
            )
        for (y, x), name, key in zip(
            data.T.reshape(3, 2, -1),
            ["UUSS", "Hypoinverse", "NonLinLoc"],
            ["reference", "hypoinverse", "nonlinloc"],
        ):
            ax.scatter(
                x,
                y,
                color=c[key],
                s=18,
                marker="x" if key == "nonlinloc" else "o",
                label=name,
            )
        ax.legend(ncol=2, loc="lower left")


def polarities(fig, c, d):
    a, b, f = fig.axes
    b.remove()
    b = fig.add_subplot(3, 1, 2, projection="polar")
    hist, colors, labels = [], [], []
    for name, key in zip(
        sorted({r[0] for r in d["counts"]}),
        ["reference", "seis", "nonlinloc", "hypoinverse"],
    ):
        x, y = zip(*[(n, p) for group, n, p in d["counts"] if group == name])
        a.scatter(x, y, color=c[key], s=24, label=f"{name} ({len(x)})")
        vals = [v for g, v in d["mechanisms"] if g == name]
        if vals:
            hist.append(vals)
            colors.append(c[key])
            labels.append(name)
    a.axhline(0.5, color=c["muted"])
    a.set(
        xlabel="Decided P polarities",
        ylabel="Fraction negative",
        title="First motions by event",
    )
    a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    b.set_theta_zero_location("N")
    b.set_theta_direction(-1)
    b.set(ylim=(0, 1), yticks=[], title="Solvay, 2000 · lower hemisphere")
    for pv, marker, key in [
        ("negative", "o", "hypoinverse"),
        ("positive", "+", "seis"),
    ]:
        points = [
            (
                np.radians(az + (180 if t > 90 else 0)),
                np.sqrt(2) * np.sin(np.radians(min(t, 180 - t)) / 2),
            )
            for az, t, p in d["rays"]
            if p == pv
        ]
        if points:
            b.scatter(*zip(*points), marker=marker, color=c[key], label=pv)
    azimuth, plunge = np.radians(d["tensor_p_axis"])
    b.scatter(azimuth, np.sqrt(2) * np.sin((np.pi / 2 - plunge) / 2), marker="s", color=c["reference"], label="TDMT P axis")
    b.legend(bbox_to_anchor=(1, 0.1), loc="lower left")
    f.hist(hist, bins=np.arange(0, 91, 10), stacked=True, color=colors, label=labels)
    f.set(xlabel="P-axis plunge (°)", ylabel="Events", title="HASH solutions")
    f.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))


def spectra(fig, c, d):
    a, b, e, f = fig.axes
    x, y, err = np.array(d["ml"], float).T
    a.errorbar(
        x, y, yerr=err, fmt="o", ms=4, color=c["seis"], lw=0.7, label="Wood–Anderson ML"
    )
    for group, key, name in zip(
        d["spectra"], ["hypoinverse", "nonlinloc"], ["S, Brune", "P, Kaneko & Shearer"]
    ):
        ml, mw, m0, fc = np.array(group, float).T
        a.scatter(ml, mw, color=c[key], s=15, label=f"Mw ({name})")
        b.scatter(m0, fc, color=c[key], s=15, label=name)
    a.plot([1.5, 4.2], [1.5, 4.2], "--", color=c["reference"])
    a.set(xlim=(1.4, 4), ylim=(1.1, 4.3), xlabel="UUSS ML", ylabel="seis magnitude")
    a.legend()
    moments = np.logspace(10.8, 15)
    for ds in (0.01, 0.1, 1, 10):
        fc = 0.3724 * 3400 / 1.74 / (7 / 16 * moments / (ds * 1e6)) ** (1 / 3)
        b.plot(moments, fc, color=c["muted"], lw=0.8)
        b.text(moments[-1], fc[-1], f"{ds} MPa", color=c["muted"])
    b.set(
        xscale="log",
        yscale="log",
        xlabel="Moment (N m)",
        ylabel="Corner frequency (Hz)",
        xlim=(6e10, 7e15),
    )
    b.legend()
    free, tstar, fixed = np.array(d["trade"], float).T
    sc = e.scatter(free, fixed, c=tstar, cmap=c["cmap"])
    fig.colorbar(sc, ax=e, label="Free t* (s)")
    e.plot([0.3, 20], [0.3, 20], "--", color=c["reference"])
    e.set(
        xscale="log",
        yscale="log",
        xlabel="Corner frequency, free t* (Hz)",
        ylabel="Fixed t* of 0.02 s (Hz)",
    )
    r = d["example"]
    for field, key in [("signal", "reference"), ("noise", "muted"), ("model", "seis")]:
        f.loglog(r["f"], r[field], label=field, color=c[key])
    f.axvline(r["fc"], ls=":", color=c["seis"])
    f.set(
        xlabel="Frequency (Hz)",
        ylabel="Displacement (m s)",
        title=f"SVWY · {r['event']} · {r['distance'] / 1000:.0f} km\nMw {r['mw']:.2f}, fc {r['fc']:.1f} Hz, t* {r['tstar']:.3f} s",
    )
    f.legend()


def relocation(fig, c, d):
    *maps, a, b = fig.axes
    for ax, key, title in zip(
        maps,
        ["start", "hypodd", "growclust"],
        ["Hypoinverse at 480 m", "HypoDD", "GrowClust"],
    ):
        for r in d["rings"]:
            ax.plot(*np.array(r).T, color=c["muted"], lw=0.7)
        x, y, z, e = d["maps"][key]
        sc = ax.scatter(x, y, c=z, cmap=c["cmap"] + "_r", vmin=-0.5, vmax=1.5)
        map_axis(ax, d["box"]["lon"], d["box"]["lat"], title)
        fig.colorbar(sc, ax=ax, label="Depth (km)", shrink=0.8)
        if key != "start":
            a.scatter(e, z, s=17, color=c[key], label=title)
    a.axhline(0.48, ls="--", color=c["reference"], label="Trona bed")
    a.axhline(0, color=c["muted"])
    a.invert_yaxis()
    a.set(xlabel="East of 109.80° W (km)", ylabel="Depth (km)", title="Little America")
    a.legend()
    for t, x in d["traces"]:
        b.plot(t, x, color=c["reference"], lw=0.65)
    b.set(
        xlabel="Time from aligned P (s)",
        ylabel="Event",
        title=f"SVWY HHZ · largest family ({len(d['traces'])} of {d['total']})",
    )


render("catalog_summary", catalog, 4, 12)
render("overview_map", overview, 2, 11)
render("depth_resolution", depth, 3, 9)
render("locations_map", locations, 2, 11)
render("polarities_mechanisms", polarities, 3, 12)
render("source_parameters", spectra, 4, 14)
render("relocation", relocation, 5, 20)
