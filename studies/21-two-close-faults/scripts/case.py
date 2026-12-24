# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another network, other pick errors or another model.

Put in your stations, the errors of your picks, the structure you suspect and the velocity
models you would use, then run scripts/run_all.sh: it gives the figures and tables of the study
for your case. Nothing here comes from seis. Lengths are in m, velocities in m/s, times in s;
x is east and y north of CENTRE, z is depth below sea level (negative above it).
"""

import os
from io import StringIO

import numpy as np
import pandas as pd
from pyproj import Proj

SEED = 21
DRAWS = int(os.environ.get("DRAWS", 10))  # independent draws of the picks and delays

# --- The network -------------------------------------------------------------------------------
# A made-up place; the model box reaches HALF_WIDTH from it to every side, so stations
# should lie within some 28 km of it, as events outside the network need room too.
CENTRE = (40.0, -40.0)  # latitude, longitude
HALF_WIDTH, BOTTOM = 40_000.0, 25_000.0

#: x and y of each station (m). Elevations are the topography's (`elevation`).
STATIONS = pd.read_csv(StringIO("""\
station,x,y
S01,-1500,2000
S02,8000,6500
S03,-9500,8500
S04,-12000,-4000
S05,3500,-9000
S06,14500,-3500
S07,2000,14500
S08,-19500,3000
S09,-17000,15500
S10,-7500,-16500
S11,12500,-16000
S12,22500,4500
S13,15000,17500
S14,-4500,24500
S15,-22500,-13000
S16,24500,-11500
"""))

# --- The events --------------------------------------------------------------------------------
#: Three parallel, plane faults. An event lies on its fault, anywhere on a patch of LENGTH along
#: the strike and HEIGHT down the dip. Fault A goes through the middle; the others lie `across` m
#: from it, at a right angle.
MIDDLE = (2_900.0, 0.0, 7_000.0)  # x, y, depth: 3 km from the velocity contrast
STRIKE, DIP = 14.0, 80.0  # degrees; along the contrast, dipping to the east
LENGTH = HEIGHT = 2_000.0
FAULTS = {"A": 0.0, "B": 150.0, "C": 500.0}
EVENTS = int(os.environ.get("EVENTS", 40))  # on each fault
#: What is relocated together: two of the faults.
CASES = {"near": ("A", "B"), "far": ("A", "C")}


def fault_axes():
    """Unit vectors (x, y, depth) along the strike, down the dip and across the faults."""
    s, d = np.radians([STRIKE, DIP])
    along = np.array([np.sin(s), np.cos(s), 0.0])
    down = np.array([np.cos(d) * np.cos(s), -np.cos(d) * np.sin(s), np.sin(d)])
    return along, down, np.cross(down, along)


# --- The picks ---------------------------------------------------------------------------------
PICKS = dict(
    # standard deviation: at the station, and more for each metre of distance; the programs get it
    error={"P": (0.05, 0.05 / 60e3), "S": (0.10, 0.10 / 60e3)},
    # share of picks missing at the station, and at 60 km (it grows with the square of distance)
    missing={"P": (0.05, 0.35), "S": (0.15, 0.55)},
    outliers=0.03,  # share of picks that are wrong ...
    outlier_size=(0.5, 2.0),  # ... by so much, early or late; the programs do not know which
    late=0.04,  # share of P picks that are late, as the first motion was missed ...
    late_mean=0.2,  # ... by so much on average (exponential)
)


# --- The delays that correlation would give ----------------------------------------------------
# One error for each record (event, station) and phase. The delay of two events is their true
# difference plus the difference of the two errors, so that a bad record spoils all its pairs.
DELAYS = dict(
    error={"P": 0.003, "S": 0.005},  # standard deviation (s) of the difference of two records
    separation=600.0,  # m: events farther apart do not look alike
    coefficient=(0.95, 0.65),  # of two events in one place, and that far apart
    cycle=0.02,  # share of the delays, drawn for each pair, that are wrong by one cycle ...
    cycle_size=0.1,  # ... early or late (s)
)


# --- The truth: a 3D structure -----------------------------------------------------------------
def elevation(x, y):
    """The surface (m above sea level): hills in the east, a flat basin in the west."""
    hills = 250 * np.sin(x / 7000 + 1) * np.cos(y / 9000) + 150 * np.sin((x + y) / 4500)
    return 700 + 300 * np.tanh((x + 2000) / 9000) + hills * (1 - basin(x, y) / 3000)


def basin(x, y):
    """Thickness (m) of the sediments below sea level."""
    return 2800 * np.exp(-(((x + 17000) / 9000) ** 2) - ((y - 4000) / 15000) ** 2)


def rock_vp(z):
    """vp (m/s) of the rock, before the fault and the basin."""
    return 6900 - 2100 * np.exp(-(z + 1000) / 6000)


def fault_side(x, y):
    """-1 west and +1 east of a steep fault, over 1 km."""
    return np.tanh((x - 6000 - 0.25 * y) / 1000)


def true_velocity(p, wave):
    """vp or vs (m/s) at the points `p`, an array (..., 3) of x, y and z.

    Above the ground the velocities go on as below it, so that a time is not bent by air.
    """
    x, y, z = np.moveaxis(np.asarray(p, float), -1, 0)
    z = np.maximum(z, -1000.0)
    rock = rock_vp(z) * (1 + 0.03 * fault_side(x, y))
    sediment = 2600 + 0.55 * (z + 1000)
    share = 1 / (1 + np.exp((z - basin(x, y) + 400) / 300))  # of sediment
    share = share * np.clip(basin(x, y) / 600, 0, 1)
    vp = rock + (np.minimum(sediment, rock) - rock) * share
    if wave == "P":
        return vp
    ratio = 1.74 - 0.03 * fault_side(x, y) + 0.06 * np.exp(-(z + 1000) / 2500)
    return vp / (ratio + (2.15 - ratio) * share)


# --- What the user has -------------------------------------------------------------------------
LAYERS = np.array([0, 1000, 2000, 3500, 5500, 8000, 11000, 15000, 20000], float)  # tops


def mean_by_depth(radius=30_000.0):
    """The truth, averaged (as travel time) over the network for each layer: tops, vp, vs."""
    x = y = np.arange(-radius, radius + 1, 2000.0)
    out = []
    for wave in "PS":
        v = []
        for top, base in zip(LAYERS, np.r_[LAYERS[1:], BOTTOM]):
            z = np.arange(top + 50, base, 100.0)
            points = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
            v.append(1 / np.mean(1 / true_velocity(points, wave)))
        out.append(np.array(v))
    return LAYERS, *out


def given_models():
    """name: the layers' tops, vp and vs."""
    return {
        "mean": mean_by_depth(),
        "textbook": (np.array([0.0, 15000.0]), np.array([6000.0, 6700.0]), np.array([3460.0, 3870.0])),
    }


# --- Places ------------------------------------------------------------------------------------
_frame = Proj(proj="aeqd", lat_0=CENTRE[0], lon_0=CENTRE[1], ellps="WGS84")


def to_latlon(x, y):
    lon, lat = _frame(np.asarray(x, float), np.asarray(y, float), inverse=True)
    return lat, lon


def to_xy(lat, lon):
    x, y = _frame(np.asarray(lon, float), np.asarray(lat, float))
    return x, y


def station_table():
    """The stations as a user has them: codes, latitude, longitude, elevation (m)."""
    lat, lon = to_latlon(STATIONS.x, STATIONS.y)
    return pd.DataFrame(dict(network="XX", station=STATIONS.station, latitude=lat, longitude=lon,
                             elevation=elevation(STATIONS.x, STATIONS.y).round(0)))
