# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures, from results/ and data/waves/ (`--redraw`: from the data beside them in fig/)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from figures import THEMES, colour, draw_figure, plt, save_figure  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
PROGRAM = {"hypoinverse": "Hypoinverse", "nonlinloc": "NonLinLoc"}
GROUP = {"above": "above the panel", "below": "below it", "beside": "beside its edge", "away": "1 km away"}
SHAPE = {"above": "o", "below": "s", "beside": "D", "away": "v"}
INK = {"light": {"above": "#0f84a6", "below": "#b4441f", "beside": "#5847b7", "away": "#5b6670"},
       "dark": {"above": "#32a0c5", "below": "#e07a5a", "beside": "#9a92ee", "away": "#9aa4ad"}}
P = case.PANEL


def mine(data, theme):
    """Map and section: layers, panel, stations and events."""
    t = THEMES[theme]
    fig, (top, cut) = plt.subplots(2, 1, figsize=(8, 10.9), layout="constrained", sharex=True, height_ratios=[2.42, 1])
    s, e = data["stations"], data["events"]
    for ax, y in ((top, "y"), (cut, "depth")):
        for group in GROUP:
            g = e[e.group == group]
            ax.plot(g.x, g[y], SHAPE[group], color=INK[theme][group], ms=5, label=f"events {GROUP[group]}")
        for kind, mark, filled, label in (("S", "^", True, "stations at the surface"), ("T", "^", False, "second network: two of them here"),
                                          ("U", "P", True, "stations underground")):
            g = s[s.station.str[0] == kind]
            ax.plot(g.x, g[y], mark, mfc=t["text"] if filled else t["surface"], mec=t["text"], ms=9, ls="none", label=label, clip_on=False)
    x, y = P["half_x"], P["half_y"]
    top.fill([-x, x, x, -x], [-y, -y, y, y], fc="none", ec=t["text"], lw=1.5, ls="--", label="panel, mined out")
    top.set(aspect="equal", ylabel="North (m)", ylim=(-1270, 1050))
    cut.fill([-x, x, x, -x], [P["roof"], P["roof"], P["floor"], P["floor"]], fc=t["text"], ec=t["text"], lw=1)
    for depth, vp in zip(data["layers"].depth_min, data["layers"].vp):
        if depth:
            cut.axhline(depth, color=t["muted"], lw=0.8)
        cut.text(1290, depth + {0: 50, 480: 3}.get(depth, 12), f"P {vp / 1000:.1f} km/s", ha="right", va="top", color=t["muted"])
    cut.set(xlabel="East (m)", ylabel="Depth (m)", ylim=(740, -10), xlim=(-1300, 1300))
    fig.legend(*top.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig


def shifts(data, theme):
    """Mean depth error of each event, without the panel and with it."""
    t = THEMES[theme]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained", sharey=True)
    for ax, (program, g) in zip(axes, data.groupby("program")):
        ax.axhline(0, color=t["muted"], lw=1)
        for n, group in enumerate(GROUP):
            k = g[g.group == group].sort_values("event")
            along = n + np.linspace(-0.27, 0.27, len(k))
            ax.vlines(along, k.solid, k.panel, color=colour(program, theme), lw=1.5)
            ax.plot(along, k.solid, "o", mfc=t["surface"], mec=t["muted"], ms=5, label="no panel")
            ax.plot(along, k.panel, "o", color=colour(program, theme), ms=5, label="with the panel")
        ax.set_xticks(range(len(GROUP)), ["above", "below", "beside", "away"])
        ax.set_title(PROGRAM[program], loc="left")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:2], labels[:2], frameon=False, loc="lower right")
        ax.grid(axis="y", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()  # (for both, as they share it)
    axes[0].set_ylabel("Depth found less true depth (m)")
    return fig


def waves_figure(data, theme):
    """Records over the panel with it and without it, and the times of the rays."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    for x, g in data["records"].groupby("x"):
        for ground, ink, width in (("solid", t["muted"], 1.0), ("panel", INK[theme]["below"], 1.6)):
            k = g[g.ground == ground]
            ax.plot(k.time, x + 80 * k.up, color=ink, lw=width, ls="-" if ground == "panel" else "--",
                    label={"solid": "without the panel", "panel": "with the panel"}[ground] if x == data["records"].x.min() else None)
    for ground, ink in (("solid", t["muted"]), ("panel", t["text"])):
        k = data["rays"][data["rays"].ground == ground]
        ax.plot(k.begins, k.x, "|", color=ink, ms=13, mew=2, label=f"first wave by the rays, {'with' if ground == 'panel' else 'without'} the panel")
    ax.axhspan(-P["half_x"], P["half_x"], color=t["grid"], alpha=0.6, lw=0)
    ax.set(xlabel="Time after the source (s)", ylabel="Place along the section (m)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncols=2)
    return fig


FIGURES = {"mine": mine, "shifts": shifts, "waves": waves_figure}
if "--redraw" in sys.argv:
    for name, draw in FIGURES.items():
        draw_figure(name, draw)
    raise SystemExit

import waves  # noqa: E402

events = pd.read_csv(RESULTS / "events.csv").query("use == 'judged'")
save_figure("mine", mine, dict(events=events[["event", "group", "x", "y", "depth"]], stations=case.STATIONS, layers=case.LAYERS))

s = pd.read_csv(RESULTS / "shifts.csv").query("network == 'surface' and model == 'true' and setting == 'plain'")
save_figure("shifts", shifts, s.pivot(index=["program", "group", "event"], columns="truth", values="depth_error").reset_index())

check = pd.read_csv(RESULTS / "ray_check.csv").query("event == 'below' and wave == 'P' and depth == 0 and frequency == @case.CHECK_FREQUENCY")
c = pd.read_csv(RESULTS / "ray_check.csv").query("wave == 'P' and ground == 'solid' and frequency == @case.CHECK_FREQUENCY")
lead = (c.onset_ms - c.ray_ms).median()
shown = check[(check.x.abs() <= 700) & (check.x % 100 == 0)]
records, largest = [], {}
for ground in ("solid", "panel"):
    motion, time = waves.load(f"times below P {ground}")
    for x in sorted(shown.x.unique()):
        up = motion[1][int(np.flatnonzero((waves.NEAR[:, 0] == x) & (waves.NEAR[:, 1] == 0))[0])]
        keep = (time > 0.12) & (time < 0.42)
        largest.setdefault(x, np.abs(up[keep]).max())  # (without the panel, for both)
        records.append(pd.DataFrame(dict(x=x, ground=ground, time=time[keep][::4], up=up[keep][::4] / largest[x])))
begins = shown.assign(begins=1e-3 * (shown.ray_ms + lead))[["x", "ground", "begins"]]
save_figure("waves", waves_figure, dict(records=pd.concat(records).round(4), rays=begins.round(4)))
