# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures: fig/{images,curves,profiles}.{png,dark.png} and their data."""

import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import records  # noqa: E402
import seis  # noqa: E402
from figures import THEMES, colour, save_figure  # noqa: E402

three = importlib.import_module("03_curves")
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
NAMES = {"geophones": "Geophones", "nanzee": "NanZee cable", "afl": "AFL cable"}
#: the modes, with markers that tell them apart too
MODES = {"light": ["#b4441f", "#1f68bc", "#b08e15"], "dark": ["#e8805f", "#7fb0f0", "#e0bd3a"]}
MARKS = ("o", "s", "^")
HERTZ = ([5, 10, 20, 40, 60], ["5", "10", "20", "40", "60"])


def images():
    """The mean image of all shots, and what the picker takes from them at once."""
    pictures, picks = [], []
    for array in case.ARRAYS:
        patches = [records.shot(array, *shot) for shot in case.shots()]
        for way in ("defaults", three.BEST):
            each = [three.image_of(patch, way) for patch in patches]
            mean = np.mean([i.data / (i.data.max(axis=0) if "amplitudes" in way else 1) for i in each], axis=0)
            hertz = each[0].get_array("frequency")
            f, v = np.flatnonzero(hertz <= 60)[::2], np.flatnonzero(case.SPEEDS <= 610)[::2]
            thin = pd.DataFrame(mean[np.ix_(v, f)].T.round(2), columns=[f"{x:.1f}" for x in case.SPEEDS[v]])
            pictures.append(pd.concat([pd.DataFrame(dict(array=array, way=way, frequency=hertz[f])), thin], axis=1))
            for mode, (curve, _) in three.picked(seis.spool(each), way, array).items():
                picks.append(pd.DataFrame(dict(array=array, way=way, mode=mode, frequency=1 / curve.period, velocity=curve.velocity.round(1))))

    def draw(data, theme):
        t = THEMES[theme]
        shade = LinearSegmentedColormap.from_list("agreement", [t["surface"], "#7d93a8" if theme == "light" else "#5f7488", t["text"]])
        fig, axes = plt.subplots(2, 3, figsize=(8.0, 6.4), sharex=True, sharey=True, layout="constrained")
        for row, (way, label) in zip(axes, (("defaults", "Defaults"), (three.BEST, "normalize=None"))):
            for ax, (array, name) in zip(row, NAMES.items()):
                p = data["image"].query("array == @array and way == @way")
                speeds = np.array([float(c) for c in p.columns[3:]])
                ax.pcolormesh(p.frequency, speeds, p.iloc[:, 3:].to_numpy(float).T, cmap=shade, vmin=0, vmax=1, shading="nearest", rasterized=True)
                for mode, c in data["picks"].query("array == @array and way == @way").groupby("mode"):
                    c = c.sort_values("frequency").iloc[::2]
                    ax.plot(c.frequency, c.velocity, MARKS[mode], ms=3.5, mew=0.4, mec=t["surface"], color=MODES[theme][mode],
                            label=f"mode {mode}")
                ax.set(xlim=(5, 60), ylim=(100, 600))
                ax.set_title(f"{name}", loc="left")
            row[0].set_ylabel(f"{label}\nPhase velocity (m/s)")
        for ax in axes[1]:
            ax.set_xlabel("Frequency (Hz)")
        axes[1, 0].legend(loc="upper right", markerscale=1.8, handletextpad=0.2)
        return fig

    save_figure("images", draw, {"image": pd.concat(pictures), "picks": pd.concat(picks).round({"frequency": 1})})


def curves():
    published = pd.read_csv(HERE / "published_curves.csv")
    mine = pd.read_csv(RESULTS / "curves.csv", dtype={"shots": str}).query("way == @three.BEST")
    each, once = mine[mine.shots != "all"], mine[mine.shots == "all"]

    def draw(data, theme):
        t = THEMES[theme]
        fig, axes = plt.subplots(1, 3, figsize=(8.0, 4.6), sharex=True, sharey=True, layout="constrained")
        for ax, (array, name) in zip(axes, NAMES.items()):
            p = data["published"].query("array == @array")
            ax.errorbar(p.frequency, p.velocity, p["std"], fmt="none", ecolor=t["muted"], elinewidth=4, alpha=0.5, label="paper")
            for mode in range(3):
                c = data["each"].query("array == @array and mode == @mode")
                ax.errorbar(c.frequency, c.velocity, c["std"], fmt=MARKS[mode], ms=4, elinewidth=0.9, color=MODES[theme][mode], label=f"seis, mode {mode}")
            f = np.geomspace(5.0, 80.0, 100)
            for wave in (2, 3, 5):  # lines of one wavelength
                ax.plot(f, wave * f, ":", lw=1, color=t["muted"])
                ax.annotate(f"{wave} m", (116 / wave, 101), color=t["muted"], ha="left", va="bottom")
            ax.set(xscale="log", xlim=(5, 80), ylim=(100, 600), title=name, xlabel="Frequency (Hz)")
            ax.set_xticks(*HERTZ)
            ax.minorticks_off()
            ax.grid(True)
        axes[0].set_ylabel("Phase velocity (m/s)")
        axes[2].legend(loc="upper right", handletextpad=0.3)
        return fig

    save_figure("curves", draw, {"published": published, "each": each.drop(columns=["way", "median"]), "once": once[["array", "mode", "frequency", "velocity"]]})


def profiles():
    p = pd.read_csv(RESULTS / "profiles.csv").query("curves == 'this study' and vp_rule == 'brocher'")  # the default
    panels = (("all", "rock", "Three modes,\nstart with P for rock"), ("all", "measured", "Three modes,\nstart with measured P"),
              ("fundamental", "measured", "Mode 0 alone,\nstart with measured P"))

    def draw(data, theme):
        t = THEMES[theme]
        fig, axes = plt.subplots(1, 3, figsize=(8.0, 5.6), sharex=True, sharey=True, layout="constrained")
        hole, paper = data["borehole"], data["paper"]
        for ax, (modes, start_vp, name) in zip(axes, panels):
            ax.fill_betweenx(paper.depth, paper.vs / 1.2, paper.vs * 1.2, color=t["muted"], alpha=0.25, lw=0, label="paper, within a factor of 1.2")
            ax.plot(paper.vs, paper.depth, color=t["muted"], lw=1.4)
            ax.step(np.r_[hole.vs, hole.vs.iloc[-1]], np.r_[hole.top, 21.0], where="pre", color=t["text"], lw=2.2, label="borehole")
            for start, line, label in (("curve", "-", "seis, start from the curve"), ("line", "--", "seis, start from a straight line")):
                m = data["seis"].query("modes == @modes and start_vp == @start_vp and start == @start")
                ax.step(np.r_[m.vs, m.vs.iloc[-1]], np.r_[m.top, 32.0], where="pre", color=colour("seis", theme), lw=1.5, ls=line, label=label)
            ax.set(ylim=(30, 0), xlim=(0, 750), title=name, xlabel="S velocity (m/s)")
            ax.grid(True)
        axes[0].set_ylabel("Depth (m)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        return fig

    save_figure("profiles", draw, {"seis": p[["modes", "start_vp", "start", "top", "bottom", "vs", "vs_uncertainty"]].round(1),
                                   "borehole": pd.read_csv(HERE / "borehole.csv"), "paper": pd.read_csv(HERE / "published_vs.csv")})


if __name__ == "__main__":
    images()
    curves()
    profiles()
