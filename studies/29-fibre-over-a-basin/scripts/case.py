# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for a cable, a ground or a kind of noise of your own.

Put in the layers and the basin you suspect, your cable, your shots and your stations, then run
scripts/run_all.sh: it gives the tables and figures of the study for your case. Nothing here comes
from seis. Lengths are in m, velocities in m/s, times in s, frequencies in Hz; x is along the
cable, which begins at x = 0; depths are below the flat ground, so a hill has negative ones.
"""

import os

import numpy as np
import pandas as pd

SEED = 29
DRAWS = int(os.environ.get("DRAWS", 10))  # independent draws of the noise and of the channels' places
WORKERS = int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1)))  # processes at a time

# --- The ground (the truth) --------------------------------------------------------------------
ROCK = pd.DataFrame(
    [(0, 2000, 900, 2100, 100, 50), (120, 3200, 1700, 2300, 200, 100), (400, 4200, 2400, 2500, 400, 200)],
    columns=["depth_min", "vp", "vs", "density", "qp", "qs"], dtype=float)
#: What fills the basin, and its outline from the steep side to the gentle one: full depth within
#: 30 m on the left; on the right it thins over 600 m to 15 m and ends there.
SOFT = dict(vp=600.0, vs=250.0, density=1800.0, qp=40.0, qs=20.0)
BASIN = pd.DataFrame({"x": [400.0, 430.0, 900.0, 1500.0], "depth": [0.0, 60.0, 60.0, 15.0]})
EDGES = {"steep": 400.0, "gentle": 1500.0}
#: The hill, on rock.
HILL = dict(top=1750.0, height=20.0, width=180.0)  # height * exp(-((x - top) / width)^2)
#: The grounds: with or without the hill, and the soft ground as the basin, nowhere or everywhere.
GROUNDS = {
    "flat": dict(hill=False, soft=None, label="Flat rock"),
    "layer": dict(hill=False, soft="everywhere", label="Flat, 60 m of soft ground everywhere"),
    "hill": dict(hill=True, soft=None, label="The hill alone"),
    "basin": dict(hill=False, soft="basin", label="The basin alone"),
    "both": dict(hill=True, soft="basin", label="Basin and hill"),
}

# --- The simulation ----------------------------------------------------------------------------
SECTION = dict(x=(-2000.0, 4000.0), bottom=2500.0)  # where the elements are as fine as the soft ground needs
#: More rock beyond it (on each side, below), in wide elements, so that no wave comes back from the
#: edges. Events send more long waves, and more of them down and out, so they need more.
ROOM = {"blow": (6000.0, 0.0), "event": (9000.0, 4500.0)}
HIGHEST = 15.0  # the mesh is fine enough up to here
DURATION = 8.0  # after each source's time 0
RATE = 100.0  # samples a second that are kept
BETWEEN = 2.5  # from one computed place on the ground to the next
BURIED = 0.5  # the fibre, below the ground

# --- The sources -------------------------------------------------------------------------------
#: Blows on the ground (x), and events: x, depth, and the moment tensor (xx, zz, xz).
BLOWS = {"blow -75": -75.0, "blow -175": -175.0, "blow 2075": 2075.0, "blow 2175": 2175.0}
#: One more blow, in the middle of the basin on the soft ground, over the two grounds that have it.
INSIDE = {"blow 955": 955.0}
EVENTS = {"event below": (953.0, 1503.0, (0.6, -0.6, 0.8)), "event beside": (-697.0, 1503.0, (0.6, -0.6, 0.8))}
CORNER = 6.0  # the spectra of all pulses fall as exp(-(f / CORNER)^2); HIGHEST is 2.5 times that
LOWEST = 0.7  # and are weak below this, as with most sensors

# --- The cable ---------------------------------------------------------------------------------
CABLE = dict(
    length=2000.0, spacing=5.0, gauge=10.0,
    longer=0.01,  # the fibre is so much longer than the way over the ground, here more, there less
    patch=50.0,  # ... which changes from one stretch of this length to the next
    known=(0.0, 1000.0, 2000.0),  # places where the channel was found by tapping
    loose=(1000.0, 1060.0), weaker=0.1, noisier=5.0,  # a stretch that hardly feels the ground
    noise=0.05,  # of each channel: standard deviation, over the median channel's largest sample
    common=0.05,  # the same at all channels at once: the interrogator's own shaking
)

# --- The stations ------------------------------------------------------------------------------
STATIONS = pd.DataFrame({"station": ["ROCK1", "SOFT1", "SOFT2", "SOFT3", "ROCK2"],
                         "x": [50.0, 600.0, 950.0, 1300.0, 1950.0]})
STATION_NOISE = 0.01  # standard deviation, over each record's largest sample

# --- What the user asks for --------------------------------------------------------------------
WINDOWS = (200.0, 400.0)  # lengths of the stretches of cable
MOVED = 50.0  # from one to the next
SPEEDS = 1 / np.linspace(1 / 100, 1 / 2500, 400)  # to try, evenly spaced in slowness
FREQUENCIES = (1.0, 12.0)  # of the image
SOFT_GUESS = (180.0, 360.0)  # S velocities of "soft soil" in building codes, for want of a measured one
