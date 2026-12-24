# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the study chose, in one place, after a trial on 11 of the 16 shots. Nothing was changed after
the first run on all of them."""

import os

import numpy as np

#: The sources and how far before the first sensor they stood (m). `SOURCES=hammer_p` is a small run.
SOURCES = {"hammer_p": "sledgehammer", "thumper_p": "Thumper", "trex_p": "T-Rex, vertical", "trex_sl": "T-Rex, in line"}
SOURCES = {k: v for k, v in SOURCES.items() if k in os.environ.get("SOURCES", ",".join(SOURCES)).split(",")}
OFFSETS = (5, 10, 20, 40)

#: The lines: the name in the files, and the shortest wave (m) that the picker may follow. On the
#: cables it is a little less than the 3 m expected, so that this limit does not decide the result.
ARRAYS = {"geophones": ("geo", 2.0), "nanzee": ("nanzee", 2.5), "afl": ("afl", 2.5)}
LONGEST = 47.0   # m, half the line
LINE = 94.0      # m, the length of the geophones' line: the authors used this much of the cables

#: The image: seis's guide, but for the band, which is that of the paper's curves.
SPEEDS = 1 / np.linspace(1 / 100, 1 / 900, 300)  # m/s, evenly spaced in slowness
IMAGE = dict(approx_resolution=0.5, approx_freq=(5.0, 90.0))  # Hz

#: The frequencies of the paper's curves, 20 a decade (Hz), and the least number of shots for a mean.
#: The paper asks for five values, of its 32 images a line (two kinds of image of each stacked shot).
FREQUENCIES = 10 ** (np.arange(14, 37) / 20)
LEAST_SHOTS = 3
PAPERS_LEAST = 5

#: A point (Hz, m/s) on the ridge of each mode, read once from the mean image of the geophones' shots
#: (02_guide_points.py). The trial used points from the paper's Figure 9, so that figure was known by
#: then. The same for every shot and all three lines.
GUIDE = {0: (15.0, 207.0), 1: (22.0, 277.0), 2: (25.0, 399.0)}

GAUGE = 2.04      # m, of both cables
CLIPPED = 500e3   # counts: the geophones' records stop near 530,000


def shots():
    """(source, distance in m) of each shot."""
    return [(source, offset) for source in SOURCES for offset in OFFSETS]
