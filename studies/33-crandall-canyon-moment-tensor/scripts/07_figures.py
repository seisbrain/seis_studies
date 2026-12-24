# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures: fig/{shapes,depths,first_motions}.{png,dark.png} and their data."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import DATA, OUT  # noqa: E402
from figures import THEMES, colour, save_figure  # noqa: E402
from invert import shape  # noqa: E402
from others import FIT_BY_DEPTH, PAPER, TENSORS  # noqa: E402

#: kinds of event: colour (light, dark), marker
KINDS = {
    "closing crack at 1 km": (("#1f68bc", "#5894e0"), "v"),
    "earthquake at 1 km": (("#b08e15", "#bc990c"), "o"),
    "earthquake at 9 km": (("#3f9b65", "#59b47d"), "s"),
}
OF_EVENT = {"collapse": ("closing crack at 1 km", "Collapse"), "earthquake": ("earthquake at 9 km", "Tremonton earthquake")}


def frame(ax, t):
    """The source-type plane: volume change against the kind of the rest."""
    ax.axhline(0, color=t["grid"], lw=1, zorder=0)
    ax.axvline(0, color=t["grid"], lw=1, zorder=0)
    ax.axhline(-0.25, color=t["muted"], lw=1, ls=":", zorder=0)
    ax.set(xlim=(-1.08, 1.08), ylim=(-0.8, 0.9))
    ax.set_xticks([-1, 0, 1], ["−1", "0", "1"])


def shapes():
    made = pd.read_csv(OUT / "made_up.csv").query("mode == 'full' and model == 0 and earth != 'the model'")
    made = made.assign(panel=(made["earth"] == "each path its own").map({True: "paths", False: "model"}))
    halves = pd.read_csv(OUT / "halves.csv")
    solutions = pd.read_csv(OUT / "solutions.csv").query("mode == 'full'")
    paper = pd.DataFrame([{"event_id": e, **shape(m)} for e, m in TENSORS.items()])

    def draw(data, theme):
        t, dark = THEMES[theme], theme == "dark"
        fig, axes = plt.subplots(1, 3, figsize=(8.0, 5.4), sharey=True, layout="constrained")
        for ax, panel, title in zip(axes, ("model", "paths"), ("Made up: earth 5 %\noff the model", "Made up: each path\nup to 10 % off")):
            for kind, (colours, marker) in KINDS.items():
                d = data["made_up"].query("panel == @panel and kind == @kind")
                ax.plot(d["t"], d["k"], marker, ms=4, mew=0, alpha=0.65, color=colours[dark], label=kind.capitalize())
            ax.set_title(title)
        ax = axes[2]
        for event_id, (kind, name) in OF_EVENT.items():
            colours, marker = KINDS[kind]
            d = data["halves"].query("event_id == @event_id")
            ax.plot(d["t"], d["k"], marker, ms=4, mew=0, alpha=0.35, color=colours[dark], label=f"{name}, 8 of 16 stations")
            d = data["solutions"].query("event_id == @event_id")
            ax.plot(d["t"], d["k"], marker, ms=9, mfc="none", mew=1.8, color=colour("seis", theme),
                    label="seis, three models" if event_id == "collapse" else None)
            d = data["paper"].query("event_id == @event_id")
            ax.plot(d["t"], d["k"], "*", ms=14, mew=0.8, mec=t["surface"], color=t["text"],
                    label="Paper" if event_id == "collapse" else None)
        ax.set_title("The two\nreal events")
        for ax in axes:
            frame(ax, t)
            ax.annotate("closing\ncrack", (1.0, -0.6), ha="right", va="top", color=t["muted"])
            ax.annotate("double couple", (0, 0), (0, 0.87), ha="center", va="top", color=t["muted"], zorder=0,
                        arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.8})
        axes[0].set_ylabel("Volume change k (−1: only closing)")
        axes[1].set_xlabel("What is left without it: 0 double couple, 1 one axis shortened (−2ε)")
        a, b = axes[0].get_legend_handles_labels(), axes[2].get_legend_handles_labels()
        fig.legend(a[0] + b[0], a[1] + b[1], loc="outside lower center", ncols=2)
        return fig

    save_figure("shapes", draw, {
        "made_up": made[["panel", "kind", "earth", "event_id", "k", "t"]].round(3),
        "halves": halves[["event_id", "draw", "k", "t"]].round(3),
        "solutions": solutions[["event_id", "model", "k", "t"]].round(3), "paper": paper[["event_id", "k", "t"]].round(3)})


def depths():
    mine = pd.read_csv(OUT / "by_depth.csv")
    paper = pd.concat([FIT_BY_DEPTH.assign(event_id="collapse"),
                       pd.DataFrame({"event_id": ["earthquake"], "depth": [9000.0], "fit": [PAPER.loc["earthquake", "fit"]]})])

    def draw(data, theme):
        t = THEMES[theme]
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.8), sharey=True, layout="constrained")
        for ax, (event_id, (_, name)) in zip(axes, OF_EVENT.items()):
            d = data["paper"].query("event_id == @event_id")
            ax.plot(d["depth"] / 1000, d["fit"], "*-", ms=9, lw=1, color=t["muted"], label="Paper, any tensor")
            for mode, line, marker, label in (("full", "-", "o", "seis, any tensor"),
                                              ("deviatoric", "--", "s", "seis, no change of volume")):
                for model, width in ((0.0, 1.8), (-0.05, 0.7), (0.05, 0.7)):
                    d = data["seis"].query("event_id == @event_id and mode == @mode and model == @model")
                    ax.plot(d["depth"] / 1000, d["fit"], line, lw=width, marker=marker if model == 0 else None, ms=4,
                            color=colour("seis", theme), label=label if model == 0 else None)
            ax.set(title=name, xlabel="Depth (km)", xlim=(0, 15.5), ylim=(0, 70), xticks=[0, 5, 10, 15])
            ax.grid(True)
        axes[0].set_ylabel("Share of the records explained (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
        return fig

    save_figure("depths", draw, {"seis": mine[["event_id", "mode", "model", "depth", "fit"]].round(2), "paper": paper})


def first_motions():
    waves = pd.read_csv(DATA / "derived" / "first_motions.csv")
    read = pd.read_csv(OUT / "first_motions.csv").set_index(["event_id", "station"])["seen"]
    waves["seen"] = [read[key] for key in zip(waves["event_id"], waves["station"])]
    early = waves[waves["time"] < 0.3].groupby(["event_id", "station"])["value"].agg(lambda x: x.abs().max())
    waves["value"] /= [early[key] for key in zip(waves["event_id"], waves["station"])]

    def draw(data, theme):
        t, dark = THEMES[theme], theme == "dark"
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 6.0), sharex=True, layout="constrained")
        for ax, (event_id, (_, name)) in zip(axes, OF_EVENT.items()):
            d = data[data["event_id"] == event_id]
            order = d.groupby("station")["distance"].first().sort_values().index
            for row, station in enumerate(order):
                x = d[d["station"] == station]
                down = x["seen"].iloc[0]
                color = {"negative": ("#1f68bc", "#5894e0")[dark], "positive": ("#b4441f", "#c55d41")[dark]}.get(down, t["muted"])
                ax.plot(x["time"], row - 0.42 * x["value"].clip(-1.15, 1.15), lw=1.3, color=color)
            ax.axvline(0, color=t["muted"], lw=0.8, ls=":")
            ax.set_yticks(range(len(order)), [s[3:] for s in order])
            ax.set(title=name, xlabel="Time after the onset (s)", ylim=(len(order) - 0.3, -0.9), xlim=(-0.6, 0.5))
        for word, color in (("down", ("#1f68bc", "#5894e0")[dark]), ("up", ("#b4441f", "#c55d41")[dark]), ("not clear", t["muted"])):
            axes[0].plot([], [], color=color, label=f"First motion {word}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
        return fig

    save_figure("first_motions", draw, waves[["event_id", "station", "distance", "seen", "time", "value"]].round(3))


if __name__ == "__main__":
    shapes()
    depths()
    first_motions()
