# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""ML by ObsPy's Wood-Anderson seismometer and Hutton and Boore's curve, without seis."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import recording  # noqa: E402

BEFORE_S, WINDOW = 1.0, 15.0  # s


def channel_ml(records):
    """One row for each event, station and horizontal component: its ML, from the largest value from
    1 s before S on, for 15 s; and `snr`, that value over the largest of the 15 s that end 1 s
    before P."""
    rows = []
    for i, e in recording.EVENTS.iterrows():
        picks = recording.catalog(recording.EVENTS.loc[[i]]).picks.set_index(["station", "phase_hint"]).time
        for j, s in case.STATIONS.iterrows():
            at = {p: round((case.BEFORE + (picks[s.station, p] - e.time).total_seconds()) * case.RATE) for p in "PS"}
            before, long = round(BEFORE_S * case.RATE), round(WINDOW * case.RATE)
            if at["S"] - before + long >= recording.SAMPLES:  # seis leaves such a channel out
                raise ValueError(f"the record of {e.event} at {s.station} ends within the window of its peak")
            km = np.hypot(s.distance, e.depth) / 1e3
            for channel, record in zip(("HHN", "HHE"), records[i, j, 1:]):
                wa = np.abs(simulate_seismometer(record.copy(), case.RATE, paz_simulate=WOODANDERSON, taper=False, zero_mean=False, pitsasim=False))
                peak = wa[at["S"] - before:at["S"] - before + long + 1].max()
                noise = max(wa[at["P"] - before - long:at["P"] - before + 1].max(), 1e-300)  # clean records have none
                ml = np.log10(peak * 1e3) + 1.110 * np.log10(km / 100) + 0.00189 * (km - 100) + 3.0
                rows.append((e.event, s.station, channel, ml, peak / noise))
    return pd.DataFrame(rows, columns=["event", "station", "channel", "ml", "snr"])
