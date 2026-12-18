# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Figure style of the case studies: one drawing function, rendered light and dark.

Every figure is drawn by a function `draw(fig, c)` that reads only the figure's
committed plot data and takes its colours from `c` (the theme's colours), and is
saved with `save(name, draw, ...)`, which writes

    fig/<name>.png (light) and fig/<name>.dark.png

Matplotlib's own colours (text, axes, ticks, grid, background) come from the two
style dicts below, so the drawing code is the same for both themes. Copy this file
into a study's scripts/ and import it after `sys.path.insert(0, str(Path(__file__).parent))`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Page backgrounds of the docs and the case-studies site.
BACKGROUND = {"light": "#fcfeff", "dark": "#1a1a1a"}

# One colour per program (seis docs/assets/programs.css): use them wherever programs
# are compared. seis is the site's terracotta; ObsPy dark yellow; and so on.
PROGRAMS = {
    "light": {
        "seis": "#b4441f", "obspy": "#b08e15", "scipy": "#1f68bc",
        "hypoinverse": "#0f84a6", "nonlinloc": "#3f9b65", "growclust": "#ce54a7",
        "hypodd": "#5847b7", "hash": "#1c7abb", "pyocto": "#049182",
        "filterpicker": "#168f70", "seisbench": "#4158bd", "sourcespec": "#825eb9",
        "seisdvv": "#9558b2",
    },
    "dark": {
        "seis": "#c55d41", "obspy": "#bc990c", "scipy": "#5894e0",
        "hypoinverse": "#32a0c5", "nonlinloc": "#59b47d", "growclust": "#cf71bd",
        "hypodd": "#7f76dc", "hash": "#58a5e4", "pyocto": "#2baea1",
        "filterpicker": "#4ab494", "seisbench": "#6985e7", "sourcespec": "#a789db",
        "seisdvv": "#ba7bd2",
    },
}

# Neutral colours for data that is not a program (references, catalogs, grids).
NEUTRAL = {
    "light": {"fg": "#222222", "muted": "#6b6b6b", "grid": "#d9d9d9", "reference": "#222222",
              "fill": "#c8c8c8", "cmap": "viridis"},
    "dark": {"fg": "#e0e0e0", "muted": "#a0a0a0", "grid": "#3a3a3a", "reference": "#e0e0e0",
             "fill": "#555555", "cmap": "plasma"},  # viridis' dark end vanishes on #1a1a1a
}

_BASE = {
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "font.size": 11,  # at most 7 in wide: about 9 pt or more where the page shows it
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

STYLES = {
    theme: {
        **_BASE,
        "figure.facecolor": BACKGROUND[theme],
        "axes.facecolor": BACKGROUND[theme],
        "savefig.facecolor": BACKGROUND[theme],
        "savefig.edgecolor": BACKGROUND[theme],
        "text.color": NEUTRAL[theme]["fg"],
        "axes.labelcolor": NEUTRAL[theme]["fg"],
        "axes.edgecolor": NEUTRAL[theme]["muted"],
        "xtick.color": NEUTRAL[theme]["fg"],
        "ytick.color": NEUTRAL[theme]["fg"],
        "grid.color": NEUTRAL[theme]["grid"],
        "legend.facecolor": BACKGROUND[theme],
        "legend.edgecolor": NEUTRAL[theme]["grid"],
        "legend.labelcolor": NEUTRAL[theme]["fg"],
    }
    for theme in ("light", "dark")
}


def colours(theme: str) -> dict:
    """The colours of one theme: the programs' and the neutral ones, in one dict."""
    return {**PROGRAMS[theme], **NEUTRAL[theme], "background": BACKGROUND[theme]}


def save(name: str, draw, fig_dir: Path, *, figsize=(7.0, 4.0), **subplots) -> list[Path]:
    """Draw `draw(fig, c)` once per theme and save fig_dir/<name>.png and <name>.dark.png.

    `figsize` is in inches; keep the width at 7 or less and prefer one or two panels
    across, so labels stay readable on a phone. `subplots` go to `plt.subplots`
    (nrows, ncols, sharex, ...) and the axes are in `fig.axes`.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for theme in ("light", "dark"):
        with plt.rc_context(STYLES[theme]):
            fig, _ = plt.subplots(figsize=figsize, layout="constrained", **subplots)
            draw(fig, colours(theme))
            path = fig_dir / (f"{name}.png" if theme == "light" else f"{name}.dark.png")
            fig.savefig(path)
            plt.close(fig)
            out.append(path)
    return out
