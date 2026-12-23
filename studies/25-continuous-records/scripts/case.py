# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything that is made up: ground, network, earthquakes, scattered waves, sites and noise, and
the options given to the programs. Change this file for another case. SI units, angles in degrees."""

import os

import numpy as np
import pandas as pd

SEED = 25
DRAWS = int(os.environ.get("DRAWS", 10))  # of everything below that is drawn

# --- The ground: flat layers with attenuation, as in study 22 --------------------------------------
LAYERS = dict(
    depth=[0.0, 2_000.0, 16_000.0, 30_000.0],
    vp=[5000.0, 6000.0, 6700.0, 8000.0],
    vs=[2900.0, 3500.0, 3850.0, 4500.0],
    density=[2500.0, 2700.0, 2850.0, 3300.0],
    qp=[400.0, 800.0, 1000.0, 1200.0],
    qs=[200.0, 400.0, 500.0, 600.0],
)

# --- The network, that of study 22 -----------------------------------------------------------------
RATE = 50.0  # samples a second
CORNERS = (0.1, 0.2, 22.0, 24.5)  # Hz: what is left of the ground's motion in the records
MIDDLE = (40.0, -40.0)  # latitude, longitude
STATIONS = pd.DataFrame(
    [("S01", 6e3, 20), ("S02", 11e3, 250), ("S03", 15e3, 130), ("S04", 20e3, 330), ("S05", 24e3, 75), ("S06", 28e3, 200),
     ("S07", 33e3, 290), ("S08", 38e3, 25), ("S09", 42e3, 160), ("S10", 47e3, 235), ("S11", 52e3, 105), ("S12", 56e3, 350)],
    columns=["station", "distance", "azimuth"],
)
STATIONS["x"] = (STATIONS.distance * np.sin(np.radians(STATIONS.azimuth))).round(0)  # m east of the middle
STATIONS["y"] = (STATIONS.distance * np.cos(np.radians(STATIONS.azimuth))).round(0)  # m north

# --- The earthquakes -------------------------------------------------------------------------------
DEPTHS = (5_000.0, 9_000.0, 13_000.0)
#: x and y (m) of the ten places where they happen
PLACES = [(-18e3, 6e3), (-12e3, -14e3), (-7e3, 17e3), (-3e3, -4e3), (2e3, 9e3), (5e3, -19e3), (8e3, 1e3), (12e3, 15e3), (16e3, -9e3), (20e3, 4e3)]
LARGEST = 3.5  # Mw; the smallest is 0
STRESS_DROP = 3e6  # Pa
AFTER = 32.0  # s of seismogram after the origin time, before the scattered waves
HOUR = 3600.0  # s
START = np.datetime64("2030-01-01T00:00:00", "ns")


def hour_of_events(kind, rng):
    """The events of an hour. `quiet`: 40, some 90 s apart, of all sizes alike, so that there are
    enough of each. `busy`: 200 at random times, ten times fewer for each unit of magnitude."""
    if kind == "quiet":
        n = 40
        seconds = 45 + 90 * np.arange(n) + rng.uniform(-10, 10, n)
        mw = rng.permutation(np.linspace(0, LARGEST, n))
    else:
        n = 200
        seconds = np.sort(rng.uniform(10, HOUR - 60, n))
        mw = -np.log10(1 - rng.uniform(size=n) * (1 - 10**-LARGEST))
    place = rng.integers(0, len(PLACES), n)
    x, y = np.array(PLACES)[place].T
    e = pd.DataFrame(dict(event=[f"e{i:03d}" for i in range(n)], seconds=seconds, mw=mw.round(2), place=place, x=x, y=y,
                          depth=rng.choice(DEPTHS, n), strike=rng.uniform(0, 360, n), dip=rng.uniform(30, 90, n), rake=rng.uniform(-180, 180, n)))
    e["m0"] = 10 ** (1.5 * e.mw + 9.1)
    vs = np.array(LAYERS["vs"])[np.searchsorted(LAYERS["depth"], e.depth, side="right") - 1]
    e["fc"] = 0.3724 * vs * (16 * STRESS_DROP / (7 * e.m0)) ** (1 / 3)
    return e


# --- What the user does not know -------------------------------------------------------------------
#: The scattered waves: after each wave, random ones that die away as exp(-t / SCATTER_DECAY). Their
#: energy, in units of that of the wave itself, and the scatter of its log10 between stations.
#: From real records: scripts/02_scatter.py, results/scatter.csv. The scatter is that of the ratio
#: `after_S` between the real stations, taken as that of the energy.
SCATTER, SCATTER_DECAY, SCATTER_SPREAD = 6.0, 8.0, 0.24
SCATTER_LENGTH = 40.0  # s
DELAY = {"P": 0.10, "S": 0.17}  # s: standard deviation of a station's delay; S follows P
SITE = 0.25  # standard deviation of a station's factor, log10
KAPPA = (0.005, 0.035)  # s: attenuation near the surface, evenly drawn
NOISE = 5.0  # dB: how much louder or quieter than the middle a station is (standard deviation)
#: Bursts of noise at one station, as from traffic: how many an hour, how long (s), how loud
#: (times the noise from 2 to 15 Hz) and in which band (Hz).
BURSTS = dict(number=10, length=(0.5, 5.0), loud=(3.0, 30.0), band=(4.0, 18.0))


def noise_level(f):
    """The noise (m/s² per root Hz) halfway in dB between Peterson's low and high noise models,
    which end at 10 Hz; above, the level of 10 Hz."""
    from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

    period = 1 / np.clip(f, 1e-3, 10.0)
    low, high = (np.interp(np.log10(period), np.log10(p[::-1] if p[0] > p[-1] else p), v[::-1] if p[0] > p[-1] else v)
                 for p, v in (get_nlnm(), get_nhnm()))
    return 10 ** ((low + high) / 2 / 20)


# --- What the user has, and gives to the programs --------------------------------------------------
#: FilterPicker and STA/LTA pick only P by default, and both associators need S by default.
PHASES = {"Z": "P", "N": "S", "E": "S"}
#: REAL searches around the station of a P pick: no event is farther from its nearest station.
SEARCH_RADIUS = 30_000.0  # m
VP, VS = 6000.0, 3500.0  # m/s: of the layer of the earthquakes, for REAL's windows


def velocity_model():
    from seis.core import velocity

    return velocity.layered_model(LAYERS["depth"], LAYERS["vp"], LAYERS["vs"])


def to_latlon(x, y):
    from pyproj import Proj

    lon, lat = Proj(proj="aeqd", lat_0=MIDDLE[0], lon_0=MIDDLE[1], ellps="WGS84")(np.asarray(x, float), np.asarray(y, float), inverse=True)
    return lat, lon


def to_xy(lat, lon):
    from pyproj import Proj

    return Proj(proj="aeqd", lat_0=MIDDLE[0], lon_0=MIDDLE[1], ellps="WGS84")(np.asarray(lon, float), np.asarray(lat, float))


def station_table():
    """The stations as seis reads them; they lie on the surface."""
    lat, lon = to_latlon(STATIONS.x, STATIONS.y)
    return pd.DataFrame(dict(network="XX", station=STATIONS.station, latitude=lat, longitude=lon, elevation=0.0))
