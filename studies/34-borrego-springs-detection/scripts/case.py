# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the study chose, in one place: the two days, the stations, the band, the rules of the comparison.
It was written down before the first run on the two days, after a trial on one hour (SEEN), but for the two WAYS
that say so and the limit of 13 in LIMITS."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
DATA, OUT = STUDY / "data", STUDY / "results"
MEASURED = DATA / "measured"  # times of single events, not committed: they would tell the published ones

#: The mainshock of magnitude 5.2, and how far from it an event counts (m)
MAINSHOCK, PLACE, RADIUS = pd.Timestamp("2016-06-10T08:04:38.7"), (33.4315, -116.4427), 15_000.0

#: The two days. `HOURS=14 bash scripts/run_all.sh` is a small run that ends six hours after the mainshock.
START = pd.Timestamp("2016-06-10")
HOURS = int(os.environ.get("HOURS", "48"))
END = START + pd.Timedelta(HOURS, "h")
DAYS = [START + pd.Timedelta(k, "D") for k in range(-(-HOURS // 24))]
QUIET = pd.Timestamp("2016-06-09")  # the day before: the noise for the thresholds
BEFORE = pd.Timestamp("2016-06-08")  # a quiet day that no threshold saw, to count false events on
#: This hour was looked at before the rules below were written, so it is left out of every score. Its known events
#: stay among the templates.
SEEN = (pd.Timestamp("2016-06-10T12:00"), pd.Timestamp("2016-06-10T13:00"))

#: The 12 sites nearest to the mainshock with three components on these days, one station a site of 1 km,
#: in order of distance. Every third is kept out of the detection, to check the events with.
NEAREST = ["AZ.TRO.HH", "AZ.LVA2.HH", "PB.B086.EH", "AZ.FRD.HH", "CI.BOR.HH", "AZ.PFO.HH",
           "AZ.SND.HH", "AZ.BZN.HH", "CI.DNR.HH", "PB.B082.EH", "CI.PMD.HH", "CI.TOR.HH"]
KEPT_OUT = NEAREST[2::3]
DETECT = [s for s in NEAREST if s not in KEPT_OUT]
#: Stations that neither the network's analysts nor the authors used: the 4 nearest sites of the
#: temporary network YN that are 2 km or more apart. Fetched from 5 h on 10 June, three hours before it began.
TEMPORARY = ["YN.TR02.HH", "YN.TR04.HH", "YN.DW01.EH", "YN.ALCY.EH"]
TEMPORARY_FROM = pd.Timestamp("2016-06-10T05:00")

#: When P and S come at the stations of the check (s after the origin), read from the median rise of the ground
#: motion after the network's events of the hour SEEN. The windows of the check at them (s from P and from S).
ARRIVALS = {"TR02": (2.7, 4.8), "TR04": (2.9, 5.0), "DW01": (2.5, 4.5), "ALCY": (2.7, 4.9),
            "B086": (3.1, 5.1), "PFO": (3.5, 6.1), "DNR": (4.0, 7.0), "TOR": (4.5, 8.0)}
P_WINDOW, S_WINDOW, BEFORE_P = (-0.1, 0.6), (-0.1, 0.9), (-2.2, -0.3)

#: The records: the authors' band and rate (Hz)
BAND, RATE = (2.0, 15.0), 50.0
#: The windows of the guide of seis.detect (s before and after the P pick)
WINDOW = dict(pre=1.0, post=8.0)
#: The detectors of 03_detect.py, by the lowest correlation with which known events share one (1: none do) and the
#: false alarms a day at a station: groups of similar events; each known event as a template of its own, seis's defaults;
#: and that with 100 false alarms in place of 1, as the guide advises where several stations must agree
DETECTORS = {"groups": (0.5, 1.0), "single": (1.0, 1.0), "single 100": (1.0, 100.0)}
#: The ways that are compared: whose detections, and how far apart (s) the origin times of the stations of an event
#: may be (1 is seis's default). `authors` is the way of the published catalog. Two were added after the first
#: comparison: `close`, whose 0.5 s was chosen by the numbers of events and of false ones, not by what is
#: published, and `authors wide`, the authors' way with seis's windows.
WAYS = {"groups": ("groups", 1.0), "single": ("single", 1.0), "single 100": ("single 100", 1.0),
        "single 100 close": ("single 100", 0.5), "authors": ("authors", None), "authors wide": ("authors wide", None)}

#: Two events are the same if their origin times are this close (s), one to one, closest first
SAME = 0.7
#: One list is moved by these times (s) to count the matches of chance
SHIFTS = (11.0, 17.0, 23.0, 29.0, 37.0, -11.0, -17.0, -23.0, -29.0, -37.0)
#: How strict: the least number of stations of an event, and the authors' limit in median absolute deviations
STATIONS = (3, 4, 5, 6, 7, 8)
LIMITS = (8.0, 9.0, 9.5, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0)

#: To count the events that chance makes of detections, those of station number i are moved by i times this (s)
APART = (37.0, 74.0, 111.0)
#: Steps of the time after the mainshock (h)
STEPS = [0.0, 0.25, 1.0, 3.0, 6.0, 12.0, 24.0, 40.0]

FEWEST = 10  # events behind a number that is published: with few, it would tell single published values


def seconds(times):
    """Seconds after START."""
    return ((pd.to_datetime(pd.Series(times)) - START) / pd.Timedelta(1, "s")).to_numpy(float)


def near(latitude, longitude):
    """Whether a place is within RADIUS of the mainshock."""
    north = (np.asarray(latitude) - PLACE[0]) * 111_200.0
    east = (np.asarray(longitude) - PLACE[1]) * 111_200.0 * np.cos(np.radians(PLACE[0]))
    return np.hypot(north, east) < RADIUS


def records(folder, stations):
    """What 02_prepare.py wrote: a spool of the records of `stations` that is read a part at a time."""
    import seis

    return seis.spool([str(DATA / "filtered" / folder / f"{s}.mseed") for s in stations]).chunk(time=None)


def known(half=None):
    """The network's events near the mainshock as event tables; `half` 0 or 1 is every second of them."""
    import pickle

    tables = pickle.loads((MEASURED / "network.pkl").read_bytes())
    if half is None:
        return tables
    order = tables.origins.query("preferred").sort_values("time").event_id
    return tables.select(order.iloc[half::2])
