# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another ground, other stations, another change or other noise.

Put in your ground, your stations and the changes you look for, then run scripts/run_all.sh: it
gives the figures and tables of the study for your case. Nothing here comes from seis. Lengths are
in m, velocities in m/s, times and lags in s, changes of velocity as fractions (0.001 is 0.1 %).
"""

import os

import numpy as np

SEED = 27
DRAWS = int(os.environ.get("DRAWS", 20))  # days of noise for each size of change
DAYS = int(os.environ.get("DAYS", 365))  # of the year
WORKERS = int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1)))  # processes at a time

# --- The ground: a section with random velocities ------------------------------------------------
GROUND = dict(
    width=40e3, depth=8e3,
    element=200.0,  # each square of this size has one velocity
    top=1200.0, rise=0.4, fastest=2600.0,  # S velocity: `top` + `rise` * depth, up to `fastest`
    vp_over_vs=1.75, density=2400.0,
    spread=0.15,  # standard deviation of the random part, the same for P and S
    size=600.0,  # of the patches that are faster or slower (von Karman, exponent 0.3)
)
STATIONS = dict(A=14e3, B=17e3, C=21e3, D=26e3)
WAVES = dict(
    rate=20.0, length=80.0,  # samples a second and seconds of the waves of one push
    step=0.0025,  # s, of SPECFEM2D
    wavelet=2.0,  # Hz, the Ricker wavelet of the push, which is taken out again
    band=(0.25, 0.4, 4.5, 6.0),  # what is kept: all from the 2nd to the 3rd (Hz)
    sources=np.arange(1e3, 39.01e3, 200.0),  # where the noise comes from
)

# --- The changes ----------------------------------------------------------------------------------
SIZES = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)  # everywhere, up and down
LAYER = -0.005  # in the uppermost row of elements alone: the top 200 m
SMALL = -0.0002  # there too, for the delay that a small change makes
BEFORE = 30  # days without a change, whose stack is the reference

QUAKE, DROP, RECOVERY, SWING = 150, 0.002, 60.0, 0.0003  # day, sizes, and days until 1/e is left


def year(day):
    """The change everywhere on each day of the year: a drop that heals, and a yearly swing."""
    day = np.asarray(day, float)
    after = day - QUAKE
    swing = SWING * (np.cos(2 * np.pi * day / 365) - 1)  # none at the start
    return swing - np.where(after >= 0, DROP * np.exp(-np.clip(after, 0, None) / RECOVERY), 0.0)


# --- The noise ------------------------------------------------------------------------------------
NOISE = dict(
    hours=24,
    spread=0.5,  # of the strengths of the places: standard deviation of the logarithm
    nearest=1000.0,  # no source is nearer to a station
    own=0.1,  # noise of each station itself, as a part of the power of the median station
    fall=1.0,  # the power of the sources goes as frequency to the minus `fall`
    season=1.0,  # in the trap: `fall` is so much more in winter and less in summer
)


def fall(day, trap):
    return NOISE["fall"] + (NOISE["season"] * np.cos(2 * np.pi * np.asarray(day, float) / 365) if trap else 0.0)
