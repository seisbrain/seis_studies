# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from results/, the catalogs and records of the first draw in data/, and case.py.

    python -I scripts/06_figures.py            # from the data
    python -I scripts/06_figures.py --redraw   # from fig/*.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import truth  # noqa: E402
from figures import THEMES, draw_figure, save_figure  # noqa: E402

RESULTS = case.STUDY / "results"
#: Colours of the two catalogs, the truth in grey; every use has a marker or a line of its own too.
INK = {"light": {"triggers": "#1f68bc", "subspace": "#b4441f", "single": "#5b6670"},
       "dark": {"triggers": "#5894e0", "subspace": "#e07a5a", "single": "#9aa4ad"}}
LABEL = {"triggers": "Triggers", "subspace": "Subspace detection", "single": "Each event alone"}
MARK = {"triggers": "o", "subspace": "s", "single": "x"}


def clean(ax, theme):
    ax.grid(color=THEMES[theme]["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def swarm(data, theme):
    """The network, the swarm seen along the strike of the main fault, and minutes of one record."""
    t = THEMES[theme]
    fig, axes = plt.subplot_mosaic([["map", "section"], ["record", "record"]], figsize=(8, 7), layout="constrained",
                                   height_ratios=[1.5, 1])
    s, e, r, m = (data[k] for k in ("stations", "events", "record", "marks"))
    ax = axes["map"]
    ax.plot(s.x / 1e3, s.y / 1e3, "^", ms=9, mfc="none", mec=t["text"])
    for row in s.itertuples():
        left = row.station == "S03"  # (else its name is on the star)
        ax.annotate(row.station, (row.x / 1e3, row.y / 1e3), xytext=(-6 if left else 6, 4), textcoords="offset points",
                    ha="right" if left else "left")
    ax.plot(0, 0, "*", ms=14, color=INK[theme]["subspace"])
    ax.set(aspect="equal", xlabel="East (km)", ylabel="North (km)", title="Stations and the swarm (star)")
    ax.margins(0.2)
    ax = axes["section"]
    for plane, marker, ink in (("main", "o", INK[theme]["subspace"]), ("second", "x", INK[theme]["triggers"])):
        g = e[e.plane == plane]
        ax.plot(g.across, g.z / 1e3, marker, ms=4, mfc="none", color=ink, label=f"{plane.capitalize()} fault")
    ax.invert_yaxis()
    ax.set(xlabel="Across the main fault (m)", ylabel="Depth (km)", title="The true events of the first draw")
    ax.legend(frameon=False, loc="lower left")
    ax = axes["record"]
    ax.plot(r.second, r.velocity, lw=0.6, color=t["text"])
    top = r.velocity.abs().max()
    for name, y in (("true", 1.15), ("triggers", 1.35), ("subspace", 1.55)):
        g = m[m.catalog == name]
        ax.plot(g.second, np.full(len(g), y * top), {"true": "|", **MARK}[name], ms=7, mew=1.5,
                mfc="none", color=t["muted"] if name == "true" else INK[theme][name])
        ax.annotate({"true": "True events", **LABEL}[name], (1.01, y * top), xycoords=("axes fraction", "data"), va="center")
    ax.set(xlim=(r.second.min(), r.second.max()), xlabel="Time (s)", ylabel="Velocity (nm/s)",
           title=f"{(r.second.max() - r.second.min()) / 60:.0f} minutes at S01, vertical, 1 to 10 Hz")
    for ax in axes.values():
        clean(ax, theme)
    return fig


def found(data, theme):
    """The share of the true events in each catalog, and the numbers above each magnitude."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4.2), layout="constrained")
    for name in ("triggers", "single", "subspace"):
        g = data["share"][data["share"].catalog == name]
        style = dict(marker=MARK[name], color=INK[theme][name], ls=":" if name == "single" else "-", mfc="none", label=LABEL[name])
        left.plot(g.magnitude, 100 * g.found / g.events, **style)
    left.axhline(50, color=THEMES[theme]["muted"], ls="--", lw=1)
    left.set(xlabel="True magnitude", ylabel="Found (%)", ylim=(-3, 103), title="Of the true events, found")
    for name, g in data["numbers"].groupby("catalog", sort=False):
        style = dict(color=THEMES[theme]["muted"], ls="--", label="Truth") if name == "truth" else dict(
            color=INK[theme][name], marker=MARK[name], mfc="none", label=LABEL[name])
        right.plot(g.magnitude, g.number, **style)
    right.set(xlabel="Magnitude (ML; of the truth: M)", ylabel="Events of this size or larger", yscale="log",
              title="Numbers, all draws together")
    for ax in (left, right):
        clean(ax, theme)
        ax.legend(frameon=False, loc="lower right" if ax is left else "lower left", handlelength=1.5)
    return fig


PANEL = {"truth": "Truth", "known": "Known events, as located", "known_dd": "Known events, relocated",
         "subspace_dd": "Subspace detection, relocated", "subspace_dd_all": "... with all correlation times",
         "subspace_dd_1": "... every event linked"}


def planes(data, theme):
    """The swarm seen along the strike of the main fault: the truth and the catalogs."""
    fig, axes = plt.subplots(3, 2, figsize=(8, 10.5), layout="constrained", sharex=True, sharey=True)
    for ax, (name, title) in zip(axes.flat, PANEL.items()):
        g = data["events"][data["events"].catalog == name]
        for plane, marker, ink in (("main", "o", INK[theme]["subspace"]), ("second", "x", INK[theme]["triggers"])):
            p = g[g.plane == plane]
            if len(p):
                ax.plot(p.across, p.down, marker, ms=4, mfc="none", color=ink,
                        label={"main": "Of the main fault", "second": "Of the second fault"}[plane])
        for _, side in data["faults"].groupby("plane"):
            ax.plot(side.across, side.down, color=THEMES[theme]["text"], lw=1)
        outside = int((~(g.across.between(-1000, 1000) & g.down.between(-1000, 1000))).sum())
        ax.set(title=title, aspect="equal", xlim=(-1000, 1000), ylim=(1000, -1000))
        ax.text(0.98, 0.97, f"{len(g)} events" + (f",\n{outside} outside" if outside else ""), transform=ax.transAxes, ha="right", va="top")
        clean(ax, theme)
    for ax in axes[-1]:
        ax.set_xlabel("Across the main fault (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth below 6 km (m)")
    handles = {}
    for ax in axes.flat:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False)
    return fig


FIGURES = {"swarm": swarm, "found": found, "planes": planes}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

MAIN = case.PLANES.iloc[0]


def across(x, y):
    """Distance from the main fault's strike line, to its right, where the fault goes down."""
    s = np.radians(MAIN.strike)
    return (np.asarray(x) - MAIN.x) * np.cos(s) - (np.asarray(y) - MAIN.y) * np.sin(s)


true = truth.truth(1)
made = pd.read_csv(case.WORK / "catalogs" / "01.csv", parse_dates=["time"])
of = {n: truth.matched(c.reset_index(drop=True), true) for n, c in made.groupby("catalog")}

import obspy  # noqa: E402

day = obspy.read(str(case.WORK / "records" / "01" / "swarm-S01.mseed")).select(channel="HHZ").merge()
day.filter("bandpass", freqmin=1, freqmax=10, corners=4, zerophase=True)
zero = obspy.UTCDateTime(case.START.isoformat())
large = true[true.magnitude.between(1.0, 1.6)].iloc[0]
begin = (large.time - case.START).total_seconds() - 240
part = day.slice(zero + begin, zero + begin + 600)[0]
record = pd.DataFrame({"second": np.arange(part.stats.npts) / case.RATE, "velocity": part.data / case.GAIN * 1e9}).round(3)[::2]
marks = []
for name, times in (("true", true.time), ("triggers", of["triggers"].time), ("subspace", of["subspace"].time)):
    second = (times - case.START).dt.total_seconds() - begin
    marks.append(pd.DataFrame({"catalog": name, "second": second[second.between(0, 600)].round(1)}))
save_figure("swarm", swarm, {"stations": case.STATIONS[["station", "x", "y"]],
                             "events": true[["plane", "z"]].assign(across=across(true.x, true.y)).round(1),
                             "record": record, "marks": pd.concat(marks)})

share = pd.read_csv(RESULTS / "found_by_magnitude.csv")
everything = []
for draw in range(1, case.DRAWS + 1):
    everything.append(truth.truth(draw)[["magnitude"]].assign(catalog="truth"))
    everything.append(pd.read_csv(case.WORK / "catalogs" / f"{draw:02d}.csv").query("catalog in ('triggers', 'subspace')")[["magnitude", "catalog"]])
everything = pd.concat(everything).dropna()
steps = np.round(np.arange(-0.4, 2.7, 0.1), 1)
numbers = pd.DataFrame([{"catalog": n, "magnitude": m, "number": int((g.magnitude >= m - 0.05).sum())}
                        for n, g in everything.groupby("catalog", sort=False) for m in steps])
save_figure("found", found, {"share": share[share.catalog.isin(["triggers", "single", "subspace"])], "numbers": numbers[numbers.number > 0]})

rows = [pd.DataFrame({"catalog": "truth", "plane": true.plane, "across": across(true.x, true.y), "down": true.z - MAIN.z})]
for name in list(PANEL)[1:]:
    c = of[name]
    c = c[c.method_id.str.contains("hypodd")] if "_dd" in name else c
    c = c[c.true >= 0]
    t = true.iloc[c.true]
    # Without the shift that all events of a catalog share (places.csv has it).
    error = pd.DataFrame({"across": across(*case.to_xy(c.latitude, c.longitude)) - across(t.x, t.y), "down": c.depth.to_numpy() - t.z.to_numpy()})
    place = pd.DataFrame({"across": across(t.x, t.y), "down": t.z.to_numpy() - MAIN.z}) + error - error.median()
    rows.append(place.assign(catalog=name, plane=t.plane.to_numpy())[["catalog", "plane", "across", "down"]])
outline = []
for fault in case.PLANES.itertuples():
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        x, y, z = case.on_plane(fault, a * fault.length / 2, b * fault.width / 2)
        outline.append({"plane": fault.plane, "across": across(x, y), "down": z - MAIN.z})
save_figure("planes", planes, {"events": pd.concat(rows).round(1), "faults": pd.DataFrame(outline).round(1)})
