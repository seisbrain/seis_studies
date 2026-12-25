# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything that is made up: ground, network, sources, sites and noise. Change this file for
another case; the other scripts take all from here. Units are SI, angles degrees."""

import os

import numpy as np
import pandas as pd

SEED = 22
DRAWS = int(os.environ.get("DRAWS", 10))  # independent draws of the noise and the sites

# --- The ground: flat layers with attenuation ----------------------------------------------------
LAYERS = dict(
    depth_min=[0.0, 2_000.0, 16_000.0, 30_000.0],
    vp=[5000.0, 6000.0, 6700.0, 8000.0],
    vs=[2900.0, 3500.0, 3850.0, 4500.0],
    density=[2500.0, 2700.0, 2850.0, 3300.0],
    qp=[400.0, 800.0, 1000.0, 1200.0],
    qs=[200.0, 400.0, 500.0, 600.0],
)

# --- The network ---------------------------------------------------------------------------------
RATE = 50.0  # samples a second
FREQMAX = 20.0  # Hz: of the spectra, as the response is taken off up to 22 Hz
MIDDLE = (40.0, -40.0)  # latitude, longitude
#: distance from the middle (m) and azimuth of 12 stations
STATIONS = pd.DataFrame(
    [("S01", 6e3, 20), ("S02", 11e3, 250), ("S03", 15e3, 130), ("S04", 20e3, 330), ("S05", 24e3, 75), ("S06", 28e3, 200),
     ("S07", 33e3, 290), ("S08", 38e3, 25), ("S09", 42e3, 160), ("S10", 47e3, 235), ("S11", 52e3, 105), ("S12", 56e3, 350)],
    columns=["station", "distance", "azimuth"],
)

# --- The sources ---------------------------------------------------------------------------------
#: Each depth is one place, all under the middle; 14 events in each, one after the other.
DEPTHS = (5_000.0, 9_000.0, 13_000.0)
MAGNITUDES = np.arange(1.5, 4.51, 0.5)
STRESS_DROPS = (1e6, 3e6, 10e6)  # Pa
START, HOUR = np.datetime64("2030-01-01T00:00:00", "ns"), np.timedelta64(3600, "s")
BEFORE, AFTER = 30.0, 60.0  # s of record before and after the origin time


def layer_at(depth):
    return int(np.searchsorted(LAYERS["depth_min"], depth, side="right") - 1)


def sources():
    """Two events at each depth and magnitude. Their stress drops go round, so that each magnitude
    has every stress drop twice; the mechanisms are drawn."""
    rng = np.random.default_rng([SEED, 1])
    rows = []
    for i, mw in enumerate(MAGNITUDES):
        for j, depth in enumerate(DEPTHS):
            for k in range(2):
                rows.append((mw, depth, STRESS_DROPS[(i + j + k) % 3]))
    e = pd.DataFrame(rows, columns=["mw", "depth", "stress_drop"])
    e.insert(0, "event", [f"e{n:02d}" for n in range(len(e))])
    e["strike"], e["dip"], e["rake"] = rng.uniform(0, 360, len(e)), rng.uniform(30, 90, len(e)), rng.uniform(-180, 180, len(e))
    e["m0"] = 10 ** (1.5 * e.mw + 9.1)
    vs = np.array(LAYERS["vs"])[[layer_at(d) for d in e.depth]]
    e["fc"] = 0.3724 * vs * (16 * e.stress_drop / (7 * e.m0)) ** (1 / 3)  # Brune's radius, Eshelby's stress drop
    e["time"] = START + np.arange(len(e)) * HOUR
    return e.round(dict(strike=1, dip=1, rake=1))


# --- What the user does not know -----------------------------------------------------------------
SITE = 0.25  # standard deviation of a station's factor, in units of magnitude (log10)
KAPPA = (0.005, 0.035)  # s: attenuation near the surface, exp(-pi kappa f), evenly drawn
NOISE = 5.0  # dB: how much louder or quieter than the middle a station is (standard deviation)


def noise_level(f):
    """The noise (m/s² per root Hz) halfway in dB between Peterson's low and high noise models,
    which end at 10 Hz; above, the level of 10 Hz."""
    from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

    period = 1 / np.clip(f, 1e-3, 10.0)
    low, high = (np.interp(np.log10(period), np.log10(p[::-1] if p[0] > p[-1] else p), v[::-1] if p[0] > p[-1] else v)
                 for p, v in (get_nlnm(), get_nhnm()))
    return 10 ** ((low + high) / 2 / 20)


# --- What the user has ---------------------------------------------------------------------------
TOO_DEEP = 10_000.0  # m: the one wrong depth that is tried


def velocity_model():
    import seis

    return seis.LayeredModel(**{name: LAYERS[name] for name in ("depth_min", "vp", "vs")})


def station_table():
    """The stations as seis reads them; they lie on the surface."""
    from pyproj import Geod

    lon, lat, _ = Geod(ellps="WGS84").fwd(np.full(12, MIDDLE[1]), np.full(12, MIDDLE[0]), STATIONS.azimuth.to_numpy(), STATIONS.distance.to_numpy())
    return pd.DataFrame(dict(network="XX", station=STATIONS.station, latitude=lat, longitude=lon, elevation=0.0))
