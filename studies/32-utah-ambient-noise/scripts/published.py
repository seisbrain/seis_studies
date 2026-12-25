# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The published velocities of our pairs (Ekström 2017), and how two sets of velocities differ. The
author names no licence for them: they are read here from data/ and nothing of a single pair is written."""
import numpy as np
import pandas as pd
from utah import DATA, PERIODS, STATIONS, pair_name

FEWEST = 7  # pairs behind a number: with fewer, two versions of a table can tell the published velocity of a pair

COLUMNS = ["a", "b", "lat_a", "lon_a", "lat_b", "lon_b", "km", "n_windows", "period", "wave", "velocity", "weight"]


def published():
    """A row per pair and period: velocity (m/s) from all windows, `summer` and `winter`; distance (m);
    `n_windows`, how many windows of four hours the author has.

    The files list each pair twice, as A-B and as B-A, with velocities up to 7 m/s apart: the mean is taken.
    """
    parts = {}
    for name, part in (("velocity", ""), ("summer", "_SUM"), ("winter", "_WIN")):
        rows = pd.concat(
            pd.read_csv(DATA / "published" / f"R{period:02.0f}_USANT15{part}.txt.gz", sep=r"\s+", names=COLUMNS)
            for period in PERIODS
        )
        ends = [rows[c].str.replace(r"(.*)-(.*)", r"\2.\1", regex=True) for c in "ab"]  # P16A-TA as TA.P16A
        ours = ends[0].isin(STATIONS) & ends[1].isin(STATIONS)
        rows = rows[ours].assign(pair=[pair_name(a, b) for a, b in zip(*(e[ours] for e in ends), strict=True)])
        both = rows.groupby(["pair", "period"])
        parts[name] = 1000 * both.velocity.mean()
        if not part:
            parts |= dict(distance=1000 * both.km.mean(), weight=1000 * both.weight.mean(), n_windows=both.n_windows.mean())
    return pd.DataFrame(parts).dropna(subset="velocity").reset_index()


def scatter(values):
    """1.4826 times the median distance from the median: the standard deviation, if the values are normally
    distributed, and hardly moved by a few that are far off."""
    values = np.asarray(values, float)
    return 1.4826 * np.median(np.abs(values - np.median(values))) if len(values) else np.nan


def blank(table, count, columns):
    """The table without the numbers in `columns` that rest on fewer than FEWEST pairs."""
    table = table.astype(dict.fromkeys(columns, float))
    table.loc[table[count] < FEWEST, columns] = np.nan
    return table


def tidy(table):
    """Percentages to two decimals, shares to four."""
    return table.round({c: 4 if c.startswith(("within", "share")) else 2 for c in table.select_dtypes("number")})


def against(ours, theirs):
    """Ours beside the published: `difference` (%), and `cycles`, how many more ours counts between the stations."""
    both = ours.merge(theirs[["pair", "period", "velocity"]], on=["pair", "period"], suffixes=("", "_published"))
    both["difference"] = 100 * (both.velocity / both.velocity_published - 1)
    both["cycles"] = both.distance / both.period * (1 / both.velocity - 1 / both.velocity_published)
    both["off"] = both.cycles.abs() > 0.5
    return both
