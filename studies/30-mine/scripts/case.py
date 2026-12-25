# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another mine: the layers, the panel, the stations, the errors of the picks.

Put in your own, EMPTY data/waves/ and run scripts/run_all.sh: it gives the tables and figures of the
study for your case. (02_simulate.py keeps the simulations that are there, and does not notice every change,
such as a station moved to the other side of the panel.) Nothing here comes from seis. Lengths are in m, velocities in m/s, times in s, frequencies in
Hz; x is east and y north of the middle of the panel, depths are below the (flat) ground.
"""

import os
from io import StringIO

import numpy as np
import pandas as pd
from pyproj import Proj

SEED = 30
DRAWS = int(os.environ.get("DRAWS", 20))  # independent draws of the picks and of the noise
WORKERS = int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1)))  # processes at a time

# --- The ground (the truth) --------------------------------------------------------------------
#: Tops of the layers. The third is the seam that is mined, 480 to 520 m deep.
LAYERS = pd.DataFrame(
    [(0, 2200, 1100, 2200), (150, 3400, 1900, 2400), (480, 2600, 1400, 2000), (520, 4200, 2400, 2600)],
    columns=["depth_min", "vp", "vs", "density"], dtype=float)
#: The mined-out panel: an empty box in the seam. Half its length and width, its roof and its floor.
PANEL = dict(half_x=200.0, half_y=200.0, roof=495.0, floor=505.0)

# --- The events --------------------------------------------------------------------------------
#: Each group: events that are judged, others from which station delays are measured, and the depths.
#: `where` is how the epicentres are drawn: on the panel (up to so far from its middle, along x and y),
#: beside its edge (so far outside it), or around a place 1 km away.
GROUPS = {
    "above": dict(n=10, delays=10, depth=(300.0, 470.0), where=("panel", 180.0)),
    "below": dict(n=10, delays=10, depth=(530.0, 700.0), where=("panel", 180.0)),
    "beside": dict(n=10, delays=10, depth=(400.0, 620.0), where=("edge", 20.0, 120.0)),
    "away": dict(n=10, delays=10, depth=(300.0, 700.0), where=("place", -900.0, -400.0, 180.0)),
}

# --- The network -------------------------------------------------------------------------------
#: Eight stations at the surface (S), other places over the panel for two of them (T), and four
#: underground (U): two in galleries of the seam, one in a borehole in the roof, one in the floor.
STATIONS = pd.read_csv(StringIO("""\
station,x,y,depth
S1,130,70,0
S2,-330,400,0
S3,480,-360,0
S4,-600,-430,0
S5,220,900,0
S6,1050,280,0
S7,-1150,180,0
S8,-120,-1150,0
U1,290,60,500
U2,-90,300,500
U3,-280,-140,430
U4,110,-290,600
T2,-110,60,0
T3,60,-130,0
"""))
_far = ["S4", "S5", "S6", "S7", "S8"]
NETWORKS = {
    "surface": ["S1", "S2", "S3", *_far],  # one stands over the panel
    "three over": ["S1", "T2", "T3", *_far],  # the same eight, two of them moved: three stand over it
    "all": ["S1", "S2", "S3", *_far, "U1", "U2", "U3", "U4"],
}

# --- The picks ---------------------------------------------------------------------------------
PICKS = dict(
    error={"P": 0.004, "S": 0.008},  # standard deviation; the programs get it
    missing={"P": 0.05, "S": 0.15},  # share of the picks that are missing
    outliers=0.03,  # share of the picks that are wrong ...
    outlier_size=(0.03, 0.1),  # ... by so much, early or late; the programs do not know which
)

# --- The section along x through the middle of the panel ----------------------------------------
#: Events with which the times of rays.py are checked against waves: x, depth. (3 m off the round
#: numbers, as a source on the side of an element is less exact.)
CHECKED = {"above": (33.0, 403.0), "below": (33.0, 563.0), "below, near the edge": (122.0, 622.0),
           "beside": (272.0, 563.0), "away": (-997.0, 503.0)}
CHECK_FREQUENCY = 40.0  # of the pulse: high, as rays are the times of the shortest waves
#: Sources for the picker and for the kinds of source: x, depth. Above the roof and below the floor of the
#: panel by 25, 40, 80 and 150 m.
SOURCES = {"above 25": (63.0, 470.0), "above 40": (-117.0, 455.0), "above 80": (23.0, 415.0), "above 150": (-67.0, 345.0),
           "below 25": (63.0, 530.0), "below 40": (-117.0, 545.0), "below 80": (23.0, 585.0), "below 150": (-67.0, 655.0)}
FREQUENCY = 20.0  # of the pulse that is simulated
RECEIVERS = np.r_[STATIONS.x[STATIONS.station.str[0] == "S"], np.arange(-1200.0, 1201.0, 100.0)]  # at the surface

#: Noise on the records for the picker: standard deviation over the largest P motion without the panel.
NOISE = (0.01, 0.03, 0.1)

#: For the kinds of source: peaks of the pulses' spectra (Hz), and noise over an event's largest motion.
PULSES, SOURCE_NOISE = (3.0, 8.0, 20.0), 0.05

# --- What the user has -------------------------------------------------------------------------
def one_velocity(bottom=700.0):
    """The velocity that gives the right time straight down to `bottom`, for P and for S."""
    thick = np.diff(np.r_[LAYERS.depth_min, bottom])
    return pd.DataFrame(dict(depth_min=[0.0], **{w: [round(bottom / (thick / LAYERS[w]).sum(), -1)] for w in ("vp", "vs")}))


def rising(layers):
    """The layers as Hypoinverse takes them: none may be slower than the one above it. Each that is
    becomes one with the layer above, with the same time straight down."""
    rows, base = [], np.r_[layers.depth_min.to_numpy()[1:], np.inf]
    for top, bottom, vp, vs in zip(layers.depth_min, base, layers.vp, layers.vs):
        if rows and (vp < rows[-1]["vp"] or vs < rows[-1]["vs"]):
            r = rows[-1]
            for w, v in (("vp", vp), ("vs", vs)):
                r[w] = (bottom - r["depth_min"]) / ((top - r["depth_min"]) / r[w] + (bottom - top) / v)
        else:
            rows.append(dict(depth_min=top, vp=vp, vs=vs))
    return pd.DataFrame(rows)


#: name: (label, layers)
MODELS = {
    "true": ("The true layers", LAYERS[["depth_min", "vp", "vs"]]),
    "fast": ("The layers, 5 % too fast", LAYERS[["depth_min", "vp", "vs"]] * [1, 1.05, 1.05]),
    "one": ("One velocity for all", one_velocity()),
}

# --- Places ------------------------------------------------------------------------------------
CENTRE = (40.0, -40.0)  # a made-up place: latitude, longitude
_frame = Proj(proj="aeqd", lat_0=CENTRE[0], lon_0=CENTRE[1], ellps="WGS84")


def to_latlon(x, y):
    lon, lat = _frame(np.asarray(x, float), np.asarray(y, float), inverse=True)
    return lat, lon


def to_xy(lat, lon):
    x, y = _frame(np.asarray(lon, float), np.asarray(lat, float))
    return x, y


def station_table(network="all"):
    """The stations as a user has them: codes, latitude, longitude, elevation (m)."""
    s = STATIONS[STATIONS.station.isin(NETWORKS[network])]
    lat, lon = to_latlon(s.x, s.y)
    return pd.DataFrame(dict(network="XX", station=s.station.to_numpy(), latitude=lat, longitude=lon,
                             elevation=-s.depth.to_numpy()))
