# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the study chose: the two events, their stations, the model and the band, all as in the paper."""
from pathlib import Path

import numpy as np
import pandas as pd
import seis

STUDY = Path(__file__).resolve().parents[1]
DATA, OUT = STUDY / "data", STUDY / "results"

# The locations of the University of Utah's network. The paper prints none, but its distances fit these to
# about 1 km. The depth is the paper's best one, below the top of its flat model.
EVENTS = pd.DataFrame({
    "event_id": ["collapse", "earthquake"],
    "time": pd.to_datetime(["2007-08-06T08:48:40.390", "2007-09-01T18:32:01.970"]),
    "latitude": [39.465333, 41.643333],
    "longitude": [-111.2365, -112.313],
    "depth": [1000.0, 9000.0],
}).set_index("event_id", drop=False)

STATIONS = {
    "collapse": ["US.DUG", *(f"TA.{s}" for s in (
        "N18A O11A O16A O18A P13A P16A P17A P18A Q14A Q16A Q18A Q19A R17A S17A T11A").split())],
    "earthquake": ["US.BW06", "UU.SRU", *(f"TA.{s}" for s in (
        "J14A J15A K14A M12A M13A M14A N13A O12A O18A P15A P16A P17A R18A S17A").split())],
}

# Table 1 of the paper, from Song and others (1996), in m, m/s and kg/m3
MODEL = seis.LayeredModel(
    depth_min=[0.0, 2500.0, 35000.0], vp=[3600.0, 6100.0, 7850.0], vs=[2050.0, 3570.0, 4530.0],
    density=[2200.0, 2800.0, 3300.0], qp=[100.0, 286.0, 600.0], qs=[40.0, 172.0, 300.0])
DEPTHS = [600.0, 800.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 9000.0, 10000.0, 15000.0]  # m, the paper's and 9 km

BAND = {"frequency_min": 0.02, "frequency_max": 0.1}  # Hz
RATE = 4.0  # samples/s: 40 times frequency_max
WINDOW = 256.0  # s: more than the farthest station's 463 km over 2000 m/s, and the 1024 samples the original takes
BEFORE = 3 * 3600.0  # s of records before each event: the noise of the made-up events

ELEMENTS = ["m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"]


def faster(share):
    """The model with all velocities larger by a share (0.05: 5 % faster)."""
    layers = MODEL.to_frame()
    return MODEL.replace(vp=layers["vp"] * (1 + share), vs=layers["vs"] * (1 + share))


def matrix(m):
    """The six elements (r up, t south, p east) as a symmetric matrix."""
    rr, tt, pp, rt, rp, tp = np.moveaxis(np.asarray(m, dtype=float), -1, 0)
    return np.stack([np.stack([rr, rt, rp], -1), np.stack([rt, tt, tp], -1), np.stack([rp, tp, pp], -1)], -2)
