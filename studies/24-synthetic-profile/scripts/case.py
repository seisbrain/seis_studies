# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another ground, another line or another kind of noise.

Put in the layers you suspect, your geophones and sensors, then run scripts/run_all.sh: it gives
the figures and tables of the study for your case. Nothing here comes from seis. Lengths are in m,
velocities in m/s, times in s; x is along the line.
"""

import os

import numpy as np
import pandas as pd

SEED = 24
DRAWS = int(os.environ.get("DRAWS", 10))  # independent draws of the noise
HOURS = int(os.environ.get("HOURS", 24))  # of the long record; the short ones are 1 h and 10 min
WORKERS = int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1)))  # processes at a time


# --- The truth: two sites ----------------------------------------------------------------------
def _site(label, *rows):
    names = ["depth_min", "vp", "vs", "density", "qs"]
    return label, pd.DataFrame(rows, columns=names, dtype=float).assign(qp=lambda m: 2 * m.qs)


#: Below 20 m the two are alike. The P velocities are those of soil: dry on top, and at least
#: that of water, 1500 m/s, below the water table.
SITES = {
    "stiffer": _site("Stiffer with depth",
                     (0, 400, 180, 1750, 50), (6, 1550, 260, 1900, 50), (20, 1800, 450, 2000, 60),
                     (60, 2500, 900, 2200, 100), (150, 4000, 1900, 2400, 200)),
    "buried": _site("Soft under stiff",
                    (0, 800, 380, 1900, 50), (5, 1500, 180, 1750, 50), (15, 1800, 450, 2000, 60),
                    (60, 2500, 900, 2200, 100), (150, 4000, 1900, 2400, 200)),
}
#: The frequency at which the ground has these velocities (Hz). Rock and soil that damp waves carry
#: high frequencies a little faster: here by 1 % at most between 3 and 30 Hz.
REFERENCE_FREQUENCY = 10.0

# --- Shots -------------------------------------------------------------------------------------
SHOTS = dict(
    geophones=2.0 * np.arange(48),
    before=np.array([5.0, 10.0, 15.0, 20.0]),  # each blow is so far before the first geophone
    rate=250.0, samples=256,
    highest=35.0,  # the hammer's spectrum is exp(-(f / highest)^2)
    noise=0.05,  # standard deviation, as a part of the median geophone's largest sample
    dead=1, loud=1, louder=10.0,  # geophones that record nothing, and `louder` times the noise
)

# --- Noise -------------------------------------------------------------------------------------
NOISE = dict(
    line=20.0 * np.arange(24),
    pair=np.array([-270.0, 730.0]),  # two more stations, in line with it
    rate=20.0, samples=512,  # of the waves of one source
    band=(0.5, 1.0, 7.5, 9.5),  # what the sources send out (Hz): all alike from the 2nd to the 3rd
    sources=6000,  # an hour
    rumble=5.0,  # each lasts so long
    spread=0.7,  # their sizes: the standard deviation of the logarithm
    # where they are: the directions from the middle of the line (degrees from +x) and distances
    # (m) between which they lie, spread evenly over the ground
    kinds={"all around": (0, 360, 1000, 2750), "one side": (115, 155, 1000, 2750),
           "near and far": (0, 360, 0, 2750)},
    nearest=100.0,  # no source is nearer to a sensor
    passing=10,  # an hour: sources that pass the line, 40 to 300 m beside it
    own=0.1,  # noise of each sensor, as a part of the median sensor's standard deviation
    dead=1, loud=1, louder=10.0,
    glitches=4,  # an hour: a step of one sensor, 200 times its usual size
)
DISTANCES = np.arange(5.0, 3300.1, 5.0)  # of the waves that are computed; the others lie between


def layer_mean(site, tops, bottom, column="vs"):
    """The truth averaged over each layer from `tops` down to `bottom`, as travel time."""
    truth = SITES[site][1]
    edges = np.r_[tops, bottom]
    z = np.linspace(edges[:-1], edges[1:], 1001)
    z = (z[1:] + z[:-1]) / 2
    values = truth[column].to_numpy()[np.searchsorted(truth.depth_min, z, side="right") - 1]
    return 1 / (1 / values).mean(0)


def mean_to(tops, vs, depth):
    """The mean velocity of the ground above `depth`: depth over travel time."""
    tops = np.asarray(tops, float)
    thick = np.clip(np.r_[tops[1:], np.inf], None, depth) - np.clip(tops, None, depth)
    return depth / np.sum(thick / np.asarray(vs, float))
