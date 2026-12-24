# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The figures: fig/{ground,sizes,year,layer}.{png,dark.png} and their data."""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import waves  # noqa: E402
from figures import THEMES, save_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METHODS = measuring.METHODS
#: a colour, a marker and a line for each method
COLOURS = {"light": ["#b4441f", "#1f68bc", "#3f9b65", "#825eb9"], "dark": ["#c55d41", "#5894e0", "#59b47d", "#a789db"]}
BOTTOM = -0.42  # %, of the figure of the layer
MARKS, LINES = "osD^", ("-", "--", "-.", ":")


def ground():
    vs = waves.velocities()
    step = case.GROUND["element"]
    z, x = np.meshgrid((np.arange(vs.shape[0]) + 0.5) * step, (np.arange(vs.shape[1]) + 0.5) * step, indexing="ij")
    pair = measuring.PAIRS[3]  # B and C
    before = pickle.loads((ROOT / "data" / "stacks" / "before.pkl").read_bytes())
    reference, day = (measuring.one_pair(p.pass_filter(lag_time=measuring.BROAD), pair).data.ravel() for p in (measuring.stacked(before), before[-1]))
    lag = np.arange(-len(day) // 2 + 1, len(day) // 2 + 1) / case.WAVES["rate"]
    top = np.abs(reference).max()

    def draw(data, theme):
        fig, (a, b) = plt.subplots(2, 1, figsize=(7.8, 6.0), layout="constrained", height_ratios=(1, 1.15))
        g = data["velocity"].pivot(index="depth", columns="x", values="vs")
        image = a.pcolormesh(g.columns, g.index, g, cmap="cividis", shading="nearest")
        fig.colorbar(image, ax=a, label="S velocity (km/s)", pad=0.01)
        for name, place in case.STATIONS.items():
            a.plot(place / 1e3, -0.25, "v", color=THEMES[theme]["text"], ms=8, clip_on=False)
            a.text(place / 1e3 + 0.5, -0.35, name, va="bottom")
        a.set(xlabel="Distance (km)", ylabel="Depth (km)", ylim=(g.index.max() + 0.1, 0))
        c = data["correlation"]
        for first, last in ((-measuring.LAGS[1], -measuring.LAGS[0]), measuring.LAGS):
            b.axvspan(first, last, color=THEMES[theme]["grid"], lw=0)
        b.plot(c.lag, c.day, color=COLOURS[theme][1], lw=0.8, label="one day")
        b.plot(c.lag, c.reference, color=COLOURS[theme][0], lw=0.8, label="30 days, the reference")
        b.set(xlim=(-60, 60), ylim=(-0.3, 0.3), xlabel="Lag (s)", ylabel="Correlation of B and C,\npart of its largest value")
        b.legend(loc="upper right", ncols=2)
        return fig

    save_figure("ground", draw, {
        "velocity": pd.DataFrame(dict(x=x.ravel() / 1e3, depth=z.ravel() / 1e3, vs=vs.ravel() / 1e3)).round(3),
        "correlation": pd.DataFrame(dict(lag=lag, day=day / top, reference=reference / top)).query("abs(lag) <= 60").round(4)})


def sizes():
    s = pd.read_csv(RESULTS / "sizes.csv").query("percent > 0")[["method", "percent", "median", "worst_tenth", "inside", "low", "high"]]

    def draw(data, theme):
        fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 7.6), sharex=True, layout="constrained", height_ratios=(1.4, 1))
        for method, colour, mark, line in zip(METHODS, COLOURS[theme], MARKS, LINES):
            m = data[data.method == method]
            a.plot(m.percent, m["median"], line, marker=mark, color=colour, ms=5, label=method)
            b.plot(m.percent, 100 * m.inside, line, marker=mark, color=colour, ms=5)
        ends = np.array([0.008, 6.5])
        a.plot(ends, ends, color=THEMES[theme]["muted"], lw=1)
        a.text(0.045, 0.06, "error as large as the change", color=THEMES[theme]["muted"], rotation=28.5, rotation_mode="anchor")
        a.set(xscale="log", yscale="log", xlim=ends, ylabel="Median error of dv/v (%)")
        a.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        b.axhline(68, color=THEMES[theme]["muted"], lw=1, ls="--")
        b.set(ylim=(-3, 103), xlabel="True change (%)", ylabel="Truth inside one stated error (%)")
        b.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        for ax in (a, b):
            ax.grid(True)
        a.legend(loc="upper left")
        return fig

    save_figure("sizes", draw, s)


def year():
    y = pd.read_parquet(ROOT / "data" / "year.parquet")
    y = y[(y.event == "BC") & (y.method.eq("stretching") | ~y.case.str.endswith("_100"))]
    y = y[y.case.str.startswith(("year", "trap_plain"))].drop(columns=["event", "stated"])

    def draw(data, theme):
        rows = [("stretching", "", 0), ("stretching", "_100", 0), ("mwcs", "", 1), ("wcc", "", 2), ("dtw", "", 3)]
        fig, axes = plt.subplots(len(rows), 2, figsize=(8.0, 10.6), sharex=True, sharey=True, layout="constrained")
        for row, (method, finer, k) in zip(axes, rows):
            for ax, name in zip(row, ("year", "trap_plain")):
                m = data[(data.method == method) & (data.case == name + finer)]
                ax.plot(m.draw, m.truth, color=THEMES[theme]["text"], lw=1.2)
                ax.plot(m.draw, m.found, ".", ms=3, color=COLOURS[theme][k])
                ax.set(ylim=(-0.33, 0.17), title=method + (", 100 Hz" if finer else ""))
                ax.grid(True)
            row[0].set_ylabel("dv/v (%)")
        for ax, text in zip(axes[0], ("A true change", "No change, noise not whitened")):
            ax.set_title(text + "\n" + ax.get_title())
        for ax in axes[-1]:
            ax.set_xlabel("Day of the year")
        return fig

    save_figure("year", draw, y.round(4))


def layer():
    t = pd.read_csv(RESULTS / "layer.csv")
    t = t[((t.freqmin != 0.5) | (t.freqmax != 2.0)) & ((t.lag_from != measuring.LAGS[0]) | (t.lag_to != measuring.LAGS[1]))]

    def draw(data, theme):
        fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.0), sharey=True, layout="constrained")
        for ax, (first, last) in zip(axes, measuring.HALVES):
            d = data[(data.lag_from == first) & (data.lag_to == last)]
            one = d[d.method == METHODS[0]].sort_values("freqmin")
            x = np.arange(len(one))
            ax.bar(x, one.true_percent, width=0.8, color=THEMES[theme]["grid"], label="true, from clean waves")
            ax.hlines(one.surface_waves, x - 0.4, x + 0.4, color=THEMES[theme]["muted"], ls="--", label="surface waves alone")
            for k, (method, colour, mark) in enumerate(zip(METHODS, COLOURS[theme], MARKS)):
                m = d[d.method == method].sort_values("freqmin")
                ax.plot(x + 0.17 * (k - 1.5), m.found_percent, mark, color=colour, ms=6, label=method)
                for i, value in enumerate(m.found_percent):
                    if value < BOTTOM:
                        ax.annotate(f"{value:.1f}", (i + 0.17 * (k - 1.5), BOTTOM), (0, 14), textcoords="offset points", ha="center",
                                    color=colour, arrowprops=dict(arrowstyle="->", color=colour))
            ax.set_xticks(x, [f"{a:g} to {b:g}" for a, b in zip(one.freqmin, one.freqmax)])
            ax.axhline(0, color=THEMES[theme]["muted"], lw=0.8)
            ax.set(title=f"Lags of {first:g} to {last:g} s", xlabel="Frequency (Hz)")
            ax.grid(True, axis="y")
            ax.set_ylim(BOTTOM, 0.02)
        axes[0].set_ylabel("dv/v (%)")
        axes[0].legend(loc="lower left")
        return fig

    save_figure("layer", draw, t[["method", "freqmin", "freqmax", "lag_from", "lag_to", "true_percent", "surface_waves", "found_percent"]])


if __name__ == "__main__":
    for figure in (ground, sizes, year, layer):
        figure()
