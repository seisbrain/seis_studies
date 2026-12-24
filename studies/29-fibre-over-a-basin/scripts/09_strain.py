# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Strain is not motion: how much stronger the basin is than the rock, by the cable and in truth.

The largest strain of each channel (the cable's strain rate integrated, 0.7 to 10 Hz) against the
largest velocity of the ground along x at the same places, and the strain times the phase velocity
that was picked for the stretch around the channel, a user's way back to velocity. It is a rough one:
stretches of 200 m gave no curve on the rock, so the speed picked at either end of the basin is carried
on over the rock, and some of the speeds are of the wrong wave.

Reads data/{observed,motion}/, data/places-*.npz and data/curves.csv. Writes
results/strain_motion.csv: basin over rock for each source and draw, on "basin", with the places of the
first and last picked speed, and how far off the corrected ratio stays (%).
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import observed  # noqa: E402
import seis  # noqa: E402

observe = import_module("02_observe")
STUDY = Path(__file__).resolve().parents[1]
BAND = (case.LOWEST, 10.0)
#: Places (m) that are compared, the basin away from its edges and the rock on both sides.
SOFT, ROCK = [(500.0, 990.0), (1070.0, 1400.0)], [(0.0, 300.0), (1600.0, 2000.0)]


def among(x, parts):
    return np.any([(x >= a) & (x <= b) for a, b in parts], axis=0)


def over(values, x):
    """Median of the basin over median of the rock."""
    return np.median(values[among(x, SOFT)]) / np.median(values[among(x, ROCK)])


def peaks(patch):
    return np.abs(patch.pass_filter(time=BAND).data).max(1)


def main():
    curves = pd.read_csv(STUDY / "data" / "curves.csv")
    rows = []
    for source in (*case.BLOWS, *case.EVENTS):
        x, along, _ = observe.motion("basin", source)
        moving = peaks(seis.Patch.from_timeseries(along, start=observed.ZERO, step=1 / case.RATE, distance=x))
        for draw in range(case.DRAWS):
            records = observed.Records("basin", draw)
            strain = peaks(records.cable(source).integrate("time"))
            with np.load(STUDY / "data" / f"places-{draw}.npz") as f:
                true_x = f["x"]
            c = curves[(curves.ground == "basin") & (curves.draw == draw) & (curves.blows == "near") & (curves.window == min(case.WINDOWS))]
            c = c.groupby("x").velocity.median()
            speed = np.interp(records.x, c.index, c.to_numpy())
            rows.append(dict(source=source, draw=draw, motion=over(np.interp(true_x, x, moving), true_x),
                             strain=over(strain, true_x), strain_times_speed=over(strain * speed, true_x),
                             first_speed_at=c.index.min(), last_speed_at=c.index.max()))
    out = pd.DataFrame(rows)
    out["overstated"] = out.strain / out.motion
    out["corrected_off"] = 100 * (out.strain_times_speed / out.motion - 1)
    out.round(3).to_csv(STUDY / "results" / "strain_motion.csv", index=False)
    print(out.groupby("source", sort=False).median(numeric_only=True).round(2))


if __name__ == "__main__":
    main()
