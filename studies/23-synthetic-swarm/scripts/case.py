# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Everything to change for another swarm, another network or other noise.

Put in your stations, their noise, the faults you suspect and the velocity model you would use,
then run scripts/run_all.sh. Nothing here comes from seis. Lengths are in m, velocities in m/s,
times in s; x is east and y north of CENTRE, z is depth below the surface, which is at sea level.
"""

import os
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj

STUDY = Path(__file__).resolve().parents[1]
#: Where the records go (some 0.4 GB for a draw).
WORK = Path(os.environ.get("WORK", STUDY / "data"))
WORKERS = int(os.environ.get("WORKERS", min(12, os.cpu_count() or 1)))

SEED = 23
DRAWS = int(os.environ.get("DRAWS", 5))  # swarms, each with its own noise


def program(name):
    """The path of an original program, in the folders of SEIS_BIN_DIR."""
    for folder in os.environ["SEIS_BIN_DIR"].split(os.pathsep):
        if (path := Path(folder) / name).is_file():
            return str(path.resolve())
    raise FileNotFoundError(f"{name} is in no folder of SEIS_BIN_DIR")


# --- The network -------------------------------------------------------------------------------
CENTRE = (46.2, 7.6)  # latitude, longitude of the swarm: a made-up place
RATE = 50.0  # samples a second
GAIN = 2e9  # counts for 1 m/s of ground velocity

#: Place of each station (m), the noise between 1 and 10 Hz (m/s, root mean square, in the mean of
#: a day) and how many bursts an hour it has at noon.
STATIONS = pd.read_csv(StringIO("""\
station,x,y,noise,bursts
S01,1700,4600,6e-8,4
S02,4500,-5400,8e-8,8
S03,-8700,-2300,5e-8,4
S04,-7700,9200,9e-8,6
S05,14500,3900,6e-8,4
S06,-6200,-16900,4e-7,12
S07,-21600,7900,5e-8,2
S08,27300,-9900,8e-8,6
"""))
#: Hours after the start of the swarm in which a station recorded nothing.
GAPS = {"S05": (8.0, 12.0)}

NOISE = float(os.environ.get("NOISE", 1.0))  # a factor on all of it


def by_day(hour):
    """The noise of people against its mean: 1.5 times at 13 h, half at 1 h."""
    return 1 + 0.5 * np.cos(2 * np.pi * (hour - 13) / 24)


# --- The velocities ----------------------------------------------------------------------------
#: The truth: tops of the layers, vp, vs, density (kg/m3), Qp, Qs.
TRUE_MODEL = pd.read_csv(StringIO("""\
depth_min,vp,vs,density,qp,qs
0,2600,1300,2100,80,40
400,4000,2200,2400,200,100
1500,5200,2950,2600,400,200
4000,5900,3400,2700,600,300
9000,6500,3760,2850,800,400
20000,7000,4050,3000,1000,500
"""), dtype=float)
#: What the user has: three layers with one Vp/Vs, 3 % too slow at the depth of the swarm, and on the
#: whole too fast on the way up: the P waves reach the stations up to 3.3 % too early, the S waves up to
#: 6.5 % (03_baseline.py).
USER_LAYERS = pd.DataFrame({"depth_min": [0.0, 2000.0, 10000.0], "vp": [4000.0, 5700.0, 6500.0]})
USER_VP_VS = 1.73

# --- The swarm ---------------------------------------------------------------------------------
START = pd.Timestamp("2026-03-02")  # of the swarm; the day before is quiet
DAYS = 1.0
#: Two planes: middle (m), strike and dip and the rake of the slip (degrees), length along the
#: strike and width along the dip (m), and the share of the background events.
PLANES = pd.read_csv(StringIO("""\
plane,x,y,z,strike,dip,rake,length,width,share
main,0,0,6000,30,65,-20,300,300,0.7
second,-450,420,5200,110,80,170,350,250,0.3
"""))
THICKNESS = 5.0  # of a plane (m, standard deviation)
REPEATS = 0.15  # share of events at the place, and with the mechanism, of an earlier one
MECHANISM_SCATTER = 7.0  # degrees, of strike, dip and rake each
STRESS_DROP, STRESS_DROP_SCATTER = 3e6, 0.2  # Pa, and the standard deviation of its log10
BRUNE_K = 0.37

SMALLEST, LARGEST, B_VALUE = -0.4, 3.2, 1.0
#: The parameters of etas (days, km, natural logarithms): a background of BACKGROUND events a day
#: and BRANCHING direct aftershocks of an event on average, over all time.
BACKGROUND = float(os.environ.get("BACKGROUND", 400.0))
BRANCHING = 0.5
ETAS = {"a": 2.3, "log10_c": -3.0, "omega": 0.1, "log10_tau": 1.0, "log10_d": 0.0, "gamma": 1.0, "rho": 0.7}


def moment(magnitude):
    """Seismic moment (N m). A unit is a factor of ten, as in the amplitudes of small events and
    so in their local magnitudes: Mw = 2/3 M + 0.6. The number is the one with which the magnitudes
    of Hutton and Boore come out right (02_records.py checks it on records without noise)."""
    return 10 ** (np.asarray(magnitude) + 10.0)


def corner(magnitude, stress_drop):
    """Corner frequency (Hz) of Brune's source, with the S velocity at the swarm."""
    return BRUNE_K * 3400.0 * (16 / 7 * stress_drop / moment(magnitude)) ** (1 / 3)


def on_plane(plane, along, down, off=0.0):
    """x, y, z of points `along` the strike and `down` the dip from the middle of a plane (a row
    of PLANES), and `off` it."""
    s, d = np.radians(plane.strike), np.radians(plane.dip)
    x = plane.x + along * np.sin(s) + down * np.cos(d) * np.cos(s) - off * np.sin(d) * np.cos(s)
    y = plane.y + along * np.cos(s) - down * np.cos(d) * np.sin(s) + off * np.sin(d) * np.sin(s)
    return x, y, plane.z + down * np.sin(d) + off * np.cos(d)


# --- Places ------------------------------------------------------------------------------------
_frame = Proj(proj="aeqd", lat_0=CENTRE[0], lon_0=CENTRE[1], ellps="WGS84")


def to_latlon(x, y):
    lon, lat = _frame(np.asarray(x, float), np.asarray(y, float), inverse=True)
    return lat, lon


def to_xy(lat, lon):
    x, y = _frame(np.asarray(lon, float), np.asarray(lat, float))
    return x, y
