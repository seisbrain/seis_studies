# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another network, other pick errors, another earth or first model.

Put in your stations, the errors of your picks, the structure you suspect and the models you would
start from, then run scripts/run_all.sh: it gives the figures and tables of the study for your
case. Nothing here comes from seis. Lengths are in m, velocities in m/s, times in s; x is east and
y north of CENTRE, z is depth below sea level (negative above it).

The network, the 3D earth and the 60 events that are only located are those of study 20.
"""

import os
from io import StringIO

import numpy as np
import pandas as pd
from pyproj import Proj
from scipy.spatial import ConvexHull

SEED = 28
DRAWS = int(os.environ.get("DRAWS", 5))  # independent draws of the picks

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
#: Each group: number of events, depths (m), and distance from the middle of the network as a
#: fraction of the distance to its edge (the hull of the stations) in that direction.
#: The events that are only located, to judge the models (those of study 20):
JUDGED = {
    "under": dict(n=22, depth=(2_000.0, 15_000.0), reach=(0.0, 0.7)),
    "edge": dict(n=14, depth=(2_000.0, 15_000.0), reach=(0.85, 1.1)),
    "shallow": dict(n=12, depth=(300.0, 2_000.0), reach=(0.0, 0.8)),
    "outside": dict(n=12, depth=(2_000.0, 15_000.0), reach=(1.35, 1.6)),
}
JUDGED_SEED = 20
#: The user's catalog, from which the model is found:
CATALOG = {
    "under": dict(n=70, depth=(2_000.0, 15_000.0), reach=(0.0, 0.7)),
    "edge": dict(n=20, depth=(2_000.0, 15_000.0), reach=(0.85, 1.1)),
    "shallow": dict(n=15, depth=(300.0, 2_000.0), reach=(0.0, 0.8)),
    "outside": dict(n=15, depth=(2_000.0, 15_000.0), reach=(1.35, 1.6)),
}
#: Which of these the user takes, as seis's guide says: well recorded ones, stations all round.
FEWEST_PICKS, WIDEST_GAP = 10, 180.0
#: Picks farther off than this (s) in the first inversion are left out of the second, `clean`; the guide's
#: number. They are not exactly the picks that were made wrong.
WRONG_PICK = 0.5

# --- The picks ---------------------------------------------------------------------------------
PICKS = dict(
    # standard deviation: at the station, and more for each metre of distance; the programs get it
    error={"P": (0.05, 0.05 / 60e3), "S": (0.10, 0.10 / 60e3)},
    # share of picks missing at the station, and at 60 km (it grows with the square of distance)
    missing={"P": (0.05, 0.35), "S": (0.25, 0.75)},
    outliers=0.03,  # share of picks that are wrong ...
    outlier_size=(0.5, 2.0),  # ... by so much, early or late; the programs do not know which
    late={"P": 0.04, "S": 0.15},  # share of picks that are late, as the onset was missed ...
    late_mean={"P": 0.2, "S": 0.3},  # ... by so much on average (exponential)
)


# --- The truth: a 3D structure (study 20) ------------------------------------------------------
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


# --- Models of layers --------------------------------------------------------------------------
TOPS = np.array([-1000.0, 1000.0, 3000.0, 6000.0, 10000.0])  # below sea level; the first reaches the ground
DEEPEST = 16_000.0  # below the deepest event: the last layer is averaged down to here


def mean_by_depth(tops=TOPS):
    """The 3D earth, averaged for each layer (as travel time) under the network: vp and vs.

    From the ground down, at points every km inside the hull of the stations. With TOPS this is the
    true mean model, and the baseline's earth of layers.
    """
    hull = ConvexHull(STATIONS[["x", "y"]]).equations
    x, y = (g.ravel() for g in np.meshgrid(*[np.arange(-30_000.0, 30_001, 1000)] * 2))
    inside = (np.stack([x, y], -1) @ hull[:, :2].T + hull[:, 2] <= 0).all(1)
    x, y = x[inside], y[inside]
    out = []
    for wave in "PS":
        v = []
        for top, base in zip(tops, np.r_[tops[1:], DEEPEST]):
            z = np.arange(top - 200 * (top == tops[0]) + 25, base, 50.0)  # (hills reach 1.1 km)
            points = np.stack(np.broadcast_arrays(x[:, None], y[:, None], z), -1)
            ground = z >= -elevation(x, y)[:, None]
            v.append(1 / np.mean(1 / true_velocity(points, wave)[ground]))
        out.append(np.round(v))
    return out


def first_models():
    """What the user may start from: {name: (label, vp, vs)}, all with the layers of TOPS."""
    vp = np.round(mean_by_depth()[0], -2)
    models = {
        "good": ("Good", vp, vp / 1.75),
        "fast": ("10 % too fast", 1.1 * vp, 1.1 * vp / 1.75),
        "ratio": ("Vp/Vs of 1.65", vp, vp / 1.65),
        "one": ("One velocity", np.full(len(TOPS), 6000.0), np.full(len(TOPS), 3460.0)),
    }
    return {k: (label, p.round(), s.round()) for k, (label, p, s) in models.items()}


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
