# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Draw each figure for the site's light and dark themes, from the data it plots.

    save_figure("catalog_summary", draw, data)

draws the figure for both themes from the data as read back from CSV, checks
both, and only then writes the data and the two images:

    fig/catalog_summary.csv        the data (a dict of tables gives
                                   fig/catalog_summary.<key>.csv, one per table)
    fig/catalog_summary.png        light theme
    fig/catalog_summary.dark.png   dark theme

`draw(data, theme)` returns a matplotlib figure and reads nothing but `data`,
the tables as read back from the CSV files (parse dates and the like inside
`draw`). A presentation fix then redraws from the committed files, without the
raw data: `draw_figure("catalog_summary", draw)`.

Rules for every figure (CONTRIBUTING.md, "Figures"):
- at most 8 inches wide, drawn at 150 dpi, and no text under 10 pt: the site
  shows figures on phones at half their pixel width, where 10 pt is about
  10 px. `save_figure` refuses a wider figure or smaller text;
- programs in the seis documentation's colours, `colour("hypoinverse", theme)`,
  with markers or line styles that differ too, so colour is never the only cue;
- an opaque background in the page's colour, so that the full-size PNG a reader
  opens from the page reads well on its own.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "fig"
DPI = 150
MAX_WIDTH_IN = 8.0
MIN_FONT_PT = 10.0

#: Per theme: text, secondary text, grid lines and the page background
#: (as the seis documentation's figures, docs/benchmarks/_plots.py).
THEMES = {
    "light": {"text": "#1d2b36", "muted": "#5b6670", "grid": "#e3e6e9", "surface": "#fcfeff"},
    "dark": {"text": "#e6e9ec", "muted": "#9aa4ad", "grid": "#2c333b", "surface": "#1a1a1a"},
}

#: One colour per program and theme: a copy of docs/assets/programs.css in
#: seisbrain/seis, the single source of these colours; update both together.
COLOURS = {
    "light": {
        "seis": "#b4441f", "obspy": "#b08e15", "scipy": "#1f68bc", "hypoinverse": "#0f84a6",
        "nonlinloc": "#3f9b65", "growclust": "#ce54a7", "hypodd": "#5847b7", "hash": "#1c7abb",
        "pyocto": "#049182", "filterpicker": "#168f70", "seisbench": "#4158bd",
        "sourcespec": "#825eb9", "seisdvv": "#9558b2",
    },
    "dark": {
        "seis": "#c55d41", "obspy": "#bc990c", "scipy": "#5894e0", "hypoinverse": "#32a0c5",
        "nonlinloc": "#59b47d", "growclust": "#cf71bd", "hypodd": "#7f76dc", "hash": "#58a5e4",
        "pyocto": "#2baea1", "filterpicker": "#4ab494", "seisbench": "#6985e7",
        "sourcespec": "#a789db", "seisdvv": "#ba7bd2",
    },
}

Data = pd.DataFrame | dict[str, pd.DataFrame]


def colour(program: str, theme: str) -> str:
    """The colour of `program` (seis, hypoinverse, growclust, ...) in `theme`."""
    return COLOURS[theme][program.lower()]


def style(theme: str) -> dict:
    """matplotlib settings for `theme`."""
    t = THEMES[theme]
    return {
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "text.color": t["text"],
        "axes.labelcolor": t["text"],
        "axes.edgecolor": t["muted"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelcolor": t["text"],
        "ytick.labelcolor": t["text"],
        "grid.color": t["grid"],
        "legend.labelcolor": t["text"],
        "legend.facecolor": t["surface"],
        "legend.edgecolor": t["grid"],
        "font.size": MIN_FONT_PT,
        "axes.titlesize": 11,
        "legend.fontsize": MIN_FONT_PT,
        "xtick.labelsize": MIN_FONT_PT,
        "ytick.labelsize": MIN_FONT_PT,
    }


def _check(name: str, fig: matplotlib.figure.Figure) -> None:
    width = fig.get_size_inches()[0]
    if width > MAX_WIDTH_IN + 1e-9:
        raise ValueError(f"{name}: {width:g} in wide; at most {MAX_WIDTH_IN:g} (stack or split the panels)")
    fig.draw_without_rendering()  # makes the automatic tick labels
    small = sorted(
        {t.get_text() for t in fig.findobj(matplotlib.text.Text)
         if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT}
    )
    if small:
        raise ValueError(f"{name}: text under {MIN_FONT_PT:g} pt: {small[:5]}")


def _plain(word: str, what: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", word):
        raise ValueError(f"{what} {word!r}: letters, digits, _ and - only, e.g. catalog_summary")
    return word


def _data_files(name: str) -> list[Path]:
    single = FIG / f"{_plain(name, 'figure name')}.csv"
    return [single] if single.exists() else sorted(FIG.glob(f"{name}.*.csv"))


def _read(name: str, files: list[Path]) -> Data:
    if files[0].name == f"{name}.csv":
        return pd.read_csv(files[0])
    return {f.name[len(name) + 1 : -len(".csv")]: pd.read_csv(f) for f in files}


def _render(name: str, draw: Callable[[Data, str], matplotlib.figure.Figure], files: list[Path], out: Path) -> None:
    """Draw and check both themes from `files`, saving the PNGs in `out`."""
    for theme, suffix in (("light", ""), ("dark", ".dark")):
        with plt.rc_context(style(theme)):
            fig = draw(_read(name, files), theme)  # a fresh copy for each theme
            try:
                _check(name, fig)
                fig.savefig(out / f"{name}{suffix}.png", dpi=DPI)
            finally:
                plt.close(fig)


def draw_figure(name: str, draw: Callable[[Data, str], matplotlib.figure.Figure]) -> None:
    """Draw fig/<name>.png and fig/<name>.dark.png from fig/<name>*.csv.

    Nothing in fig/ changes unless both themes pass the checks.
    """
    files = _data_files(name)
    if not files:
        raise FileNotFoundError(f"no data for {name} in {FIG}")
    with tempfile.TemporaryDirectory(prefix=".draw-", dir=FIG) as tmp:
        _render(name, draw, files, Path(tmp))
        for png in Path(tmp).iterdir():
            png.replace(FIG / png.name)


def save_figure(name: str, draw: Callable[[Data, str], matplotlib.figure.Figure], data: Data) -> None:
    """Draw figure `name` for both themes from `data`, then write its data and PNGs to fig/.

    Nothing in fig/ changes unless both themes pass the checks.
    """
    _plain(name, "figure name")
    if isinstance(data, pd.DataFrame):
        tables = {name: data}
    elif data:
        tables = {f"{name}.{_plain(key, 'table name')}": table for key, table in data.items()}
    else:
        raise ValueError(f"{name}: no data")
    FIG.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".draw-", dir=FIG) as tmp:
        tmp = Path(tmp)
        for stem, table in tables.items():
            table.to_csv(tmp / f"{stem}.csv", index=False)
        _render(name, draw, sorted(tmp.glob("*.csv")), tmp)
        old = _data_files(name)
        for path in tmp.iterdir():  # renames on the same disk
            path.replace(FIG / path.name)
        for path in old:  # tables the figure no longer has
            if path.stem not in tables:
                path.unlink()
