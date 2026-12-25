# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything that is made up: ground, stress, faults, network and errors. Change this file for
another case; the other scripts take all from here. Units are SI, angles degrees; vectors are
north, east, down. Nothing here comes from seis."""

import os

import numpy as np
import pandas as pd
from pyproj import Proj

SEED = 26
DRAWS = int(os.environ.get("DRAWS", 50))  # new earthquakes and new errors in each
TENSOR_DRAWS = min(DRAWS, int(os.environ.get("TENSOR_DRAWS", 10)))  # of them, those with moment tensors

# --- The ground: study 22's four layers, and what the user takes for it --------------------------
LAYERS = dict(
    depth_min=[0.0, 2_000.0, 16_000.0, 30_000.0],
    vp=[5000.0, 6000.0, 6700.0, 8000.0],
    vs=[2900.0, 3500.0, 3850.0, 4500.0],
    density=[2500.0, 2700.0, 2850.0, 3300.0],
    qp=[400.0, 800.0, 1000.0, 1200.0],
    qs=[200.0, 400.0, 500.0, 600.0],
)
#: The textbook's two layers, as in study 20, with the density and Q that ISOLA needs.
TEXTBOOK = dict(depth_min=[0.0, 15_000.0], vp=[6000.0, 6700.0], vs=[3460.0, 3870.0],
                density=[2700.0, 2850.0], qp=[600.0, 1000.0], qs=[300.0, 500.0])

# --- The stress: S1 horizontal, S2 vertical, and faults that slip in it --------------------------
VOLUMES = pd.DataFrame(dict(volume=["west", "east"], x_min=[-10e3, 2e3], x_max=[-2e3, 10e3], shmax=[10.0, 40.0]))
HALF_LENGTH = 5e3  # m: the volumes reach from 5 km south to 5 km north
DEPTHS = (5e3, 13e3)
PHI = 0.5
FRICTION, LEAST_INSTABILITY = 0.6, 0.6
EVENTS_EACH = 75

# --- The sizes: the 20 largest events, 10 in each volume, are large enough for a moment tensor ---
LARGEST_EACH = 10
LARGEST = (3.5, 4.5)  # Mw, evenly drawn
STRESS_DROP = 3e6  # Pa

# --- The network -----------------------------------------------------------------------------------
MIDDLE = (40.0, -40.0)  # latitude, longitude
#: distance from the middle (m) and azimuth: study 22's 12 stations, then 18 more
_PLACES = [(6, 20), (11, 250), (15, 130), (20, 330), (24, 75), (28, 200), (33, 290), (38, 25), (42, 160), (47, 235), (52, 105), (56, 350),
           (9, 160), (13, 310), (17, 210), (18, 50), (22, 275), (25, 110), (26, 5), (30, 240), (32, 150), (35, 60), (36, 320), (40, 265),
           (43, 95), (45, 190), (48, 305), (50, 45), (54, 135), (58, 220)]
STATIONS = pd.DataFrame(dict(station=[f"S{i + 1:02d}" for i in range(30)], distance=[1e3 * d for d, _ in _PLACES],
                             azimuth=[float(a) for _, a in _PLACES]))
STATIONS["x"] = STATIONS.distance * np.sin(np.radians(STATIONS.azimuth))
STATIONS["y"] = STATIONS.distance * np.cos(np.radians(STATIONS.azimuth))
NETWORKS = (12, 30)  # the first 12, or all

# --- What is measured, and its errors ---------------------------------------------------------------
PRESENT = 0.8  # the share of P waves that are recorded and picked at all
POLARITY_NOISE = 0.1  # of the first motion, whose size is 1 where P is strongest and 0 at a nodal plane
UNREAD = 0.1  # a first motion that looks smaller than this gives no polarity
FLIPPED = 0.03  # of the polarities that are read, turned over by mistake
RATIO_ERROR = 0.3  # of log10 S/P, new for each record
SITE_RATIO = 0.2  # of log10 S/P, the same for all events at a station
PLACE_ERROR = (1e3, 1e3, 2e3)  # m: east, north, depth
TIME_ERROR = 0.3  # s
NOISE = 5.0  # dB: how much louder or quieter than the middle a station is, as in study 22

# --- The records of the 20 largest events -----------------------------------------------------------
RATE = 8.0  # samples a second
MADE_AT = 16.0  # samples a second at which hspec96 computes them: at 8 its traces were 3 to 6 % off
BAND = (0.05, 0.15)  # Hz: of the moment tensors
BEFORE, AFTER = 520.0, 140.0  # s of record before and after the true origin time; ISOLA measures the noise in the 512 s before it
SHAKING = 64.0  # s after which the ground is at rest again; with 32 the deepest records were 3.7 % off at 68 km
START, HOUR = np.datetime64("2030-01-01T00:00:00", "ns"), np.timedelta64(3600, "s")

_frame = Proj(proj="aeqd", lat_0=MIDDLE[0], lon_0=MIDDLE[1], ellps="WGS84")


def to_latlon(x, y):
    lon, lat = _frame(np.asarray(x, float), np.asarray(y, float), inverse=True)
    return lat, lon


def stress(shmax):
    """The stress (tension positive, S1 - S3 = 1, S3 = 0) with S1 horizontal at `shmax`, S2 vertical."""
    a = np.radians(shmax)
    s1 = np.array([np.cos(a), np.sin(a), 0.0])
    return -(np.outer(s1, s1) + PHI * np.diag([0.0, 0.0, 1.0]))


def instability(tensor, normal):
    """1 for the plane closest to failure at this friction, 0 for the one farthest from it."""
    traction = normal @ tensor
    along = np.einsum("ij,ij->i", traction, normal)
    shear = np.sqrt(np.maximum(np.einsum("ij,ij->i", traction, traction) - along**2, 0))
    return (shear + FRICTION * (along + 1)) * 2 / (np.hypot(1, FRICTION) + FRICTION)


def faults(rng, tensor, n):
    """Strike, dip and rake of `n` faults: planes of all directions, kept the more often the closer
    they are to failure, which slip along the shear stress on them."""
    kept = np.empty((0, 3))
    while len(kept) < n:
        new = rng.normal(size=(500, 3))
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        chance = (instability(tensor, new) - LEAST_INSTABILITY) / (1 - LEAST_INSTABILITY)
        kept = np.vstack([kept, new[rng.uniform(size=500) < chance]])
    normal = kept[:n] * np.where(kept[:n, 2:] > 0, -1, 1)  # up, into the hanging wall
    traction = normal @ tensor
    slip = traction - np.einsum("ij,ij->i", traction, normal)[:, None] * normal
    slip /= np.linalg.norm(slip, axis=1, keepdims=True)
    strike = np.arctan2(-normal[:, 0], normal[:, 1])
    dip = np.arccos(-normal[:, 2])
    rake = np.arctan2(-slip[:, 2] / np.sin(dip), slip[:, 0] * np.cos(strike) + slip[:, 1] * np.sin(strike))
    return np.degrees(strike) % 360, np.degrees(dip), np.degrees(rake)


def noise_level(f):
    """The noise (m/s² per root Hz) halfway in dB between Peterson's low and high noise models,
    which end at 10 Hz; above, the level of 10 Hz. From study 22."""
    from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

    period = 1 / np.clip(f, 1e-3, 10.0)
    low, high = (np.interp(np.log10(period), np.log10(p[::-1] if p[0] > p[-1] else p), v[::-1] if p[0] > p[-1] else v)
                 for p, v in (get_nlnm(), get_nhnm()))
    return 10 ** ((low + high) / 2 / 20)
