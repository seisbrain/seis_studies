# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the study chose, in one place: the two days, the stations, the ways, the rules of the comparison.
Written down before the first run on the two days, after a trial on one hour of a third day (15 March 2020). The recipe
of the classic pickers is newer: see RECIPES."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
DATA, OUT = STUDY / "data", STUDY / "results"
MEASURED = DATA / "measured"  # picks and events of this study, not committed

#: The two days, chosen by how complete the records are and by the number of events (data/SOURCE.md).
#: A small run on a part of them: DAYS=2020-02-09 HOURS=7-9 bash scripts/run_all.sh
DAYS = os.environ.get("DAYS", "2020-02-09,2019-07-23").split(",")
FIRST, LAST = (int(h) for h in os.environ.get("HOURS", "0-24").split("-"))


def span(day):
    return pd.Timestamp(day) + pd.Timedelta(FIRST, "h"), pd.Timestamp(day) + pd.Timedelta(LAST, "h")


#: Where the wells and most of the events are, and the metres of a degree there
CENTRE = (64.05, -21.33)
M_LAT, M_LON = 111_400.0, 111_320.0 * np.cos(np.radians(CENTRE[0]))

#: The national network's stations that are near; its others are 80 km away and more. Of the project's (2C) and the
#: operator's (OR) all are taken.
NATIONAL = ["BJA", "EDA", "HEI", "KAS", "KRO", "SAN", "SOL", "VOS"]

#: The pickers. "half speed": the records of 200 samples a second are given to the network as if they were of 100, so
#: that an event looks twice as long and half as high in frequency.
NETWORKS = {"PhaseNet": "phasenet", "EQTransformer": "eqtransformer"}
#: The classic recipe: the records that FilterPicker gets, those that AR-AIC gets, in windows around FilterPicker's
#: picks, and those that `refine` gets (None: it is left out). They are filtered causally in a band (Hz), or RAW.
#: "guide": one copy for all three, as in the guide of seis.pick since 25 December 2026. That change came from study 23
#: and from a comparison on these two days, so they are no independent test of it. AR-AIC's band of 5 to 40 Hz was chosen
#: with half speed, on an hour of another day; every station records the 100 samples a second that it needs.
RAW, GUIDE, NEAR = (), (2.0, 20.0), (5.0, 40.0)
RECIPES = {
    "AR-AIC, guide": (GUIDE, GUIDE, GUIDE),
    "AR-AIC, guide, not refined": (GUIDE, GUIDE, None),
    "AR-AIC, guide, refined on 1 to 15 Hz": (GUIDE, GUIDE, (1.0, 15.0)),
    "AR-AIC, guide, refined on raw records": (GUIDE, GUIDE, RAW),
    "AR-AIC and refine on raw records": (GUIDE, RAW, RAW),
    "AR-AIC, 5 to 40 Hz": (NEAR, NEAR, NEAR),
    "AR-AIC, 5 to 40 Hz, not refined": (NEAR, NEAR, None),
}
#: AR-AIC's own band for its first search: the default, 1 to 15 Hz, or the same as that of the records
SEARCH = {GUIDE: {}, NEAR: {"frequency_min": NEAR[0], "frequency_max": NEAR[1]}}
#: The recipes that go on to events; of the others only the picks are compared (10_recipes.py)
CLASSIC = ["AR-AIC, guide", "AR-AIC, 5 to 40 Hz", "AR-AIC, 5 to 40 Hz, not refined"]

#: The ways from picks to events, one change from each to the next: whose picks, and the options of the associator.
#: "check" is the smallest number of picks that the check of 03_associate.py allows.
STEPS = {"": {}, ", 0.5 s": {"max_residual": 0.5}, ", 0.5 s, min_picks checked": {"max_residual": 0.5, "min_picks": "check"}}
WAYS = {picker + step: (picker, options) for network in NETWORKS for picker in (network, f"{network}, half speed")
        for step, options in STEPS.items()}
WAYS |= {"FilterPicker": ("FilterPicker", {"settings": {"min_interevent_time": 10.0}}),  # as its guide advises for triggers
         **{name: (name, {}) for name in CLASSIC}}
#: The ways that are followed step by step to the relocated catalog, from the defaults to the last change
CHAINS = ["PhaseNet", *(f"PhaseNet, half speed{step}" for step in STEPS)]
BEST = CHAINS[-1]
#: Octo's own `min_picks`, of the ways that name none, and the depth (m) of the lowest boxes, 1.25 km high, of its
#: search down to 40 km
MIN_PICKS, BOTTOM = 8, 38_750.0

#: The check of `min_picks`: each station's picks are moved by up to this time (s), so often; the smallest number of
#: picks is taken with at most this many chance events in one found
MOVED, DRAWS, CHANCE, TRIED = 30.0, 20, 1 / 50, (6, 7, 8, 9, 10, 11, 12)

#: Two events are the same if their origin times are this close (s), one to one, closest first. The paper: 30 s, 0.1°
SAME, SAME_PAPER = 1.5, (30.0, 0.1)
#: One list is moved by these times (s) to count the matches of chance
SHIFTS = (-300, -200, -100, -50, 50, 100, 200, 300)
#: A pick is the operator's if it is this close (s); an event is misplaced if its epicentre is this far off (m)
SAME_PICK, FAR = 0.3, 2000.0
#: Every fourth station by distance is kept out of one more run; a pick there within this time (s) of the prediction
#: counts, and an event is seen with two
KEPT_OUT, SEEN, SEEN_PICKS = slice(2, None, 4), 0.4, 2

#: Records are cut to this window (s) around each event. A 24-bit recorder is full at 8,388,608 counts: from this
#: value on, a record counts as clipped, and its station is left out for this event
KEEP, FULL = (-8.0, 40.0), 8.0e6
#: The band for the correlations (Hz)
CC_BAND = (5.0, 25.0)

#: The velocity model: the operator's events of these dates and magnitudes, with so many P and S picks and a gap
#: (degrees) below this. The layers are the published ones down to the last that starts above 7 km, below which its
#: authors have no resolution; they trust it between these depths (m)
MODEL_EVENTS = {"start": "2018-12-01", "end": "2020-08-01", "min_magnitude": 1.5, "min_p": 8, "min_s": 8, "max_gap": 180.0}
DEEPEST, TRUSTED = 7000.0, (1000.0, 6000.0)
