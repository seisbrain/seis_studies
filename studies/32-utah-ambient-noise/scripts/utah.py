# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the scripts share: the stations, the months, the periods and the model that counts the cycles."""
import os
from pathlib import Path

import pandas as pd
import seis

STUDY = Path(__file__).resolve().parents[1]
DATA, OUT = STUDY / "data", STUDY / "results"
MEASURED = DATA / "measured"  # velocities of single pairs, not committed: they would tell the published ones

MINE = (39.468, -111.225)  # Crandall Canyon, the middle of the area
# The 16 stations nearest to the mine, and 4 at 264 to 298 km for the long periods.
STATIONS = [f"TA.{s}" for s in (
    "P16A P17A Q16A O16A P18A O17A P15A Q18A Q15A R17A R16A O18A O15A P14A N16A M19A T18A L15A S19A"
).split()] + ["US.DUG"]
MONTHS = pd.date_range("2007-11-01", periods=12, freq="MS")  # all 20 ran from then to October 2008
PERIODS = [5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]  # s, those of the author

# The reference model: Song et al. (1996), as Table 1 of Ford et al. (2008) prints it for this mine
SONG = seis.LayeredModel(depth_min=[0.0, 2500.0, 35000.0], vp=[3600.0, 6100.0, 7850.0], vs=[2050.0, 3570.0, 4530.0],
                         density=[2200.0, 2800.0, 3300.0])


def pair_name(a, b):
    """One name for a pair, whichever station comes first: `TA.P16A-US.DUG`."""
    return "-".join(sorted((a, b)))


def chosen_months():
    """All months, or the first ones for a small run: N_MONTHS=1 bash scripts/run_all.sh."""
    return MONTHS[: int(os.environ.get("N_MONTHS", len(MONTHS)))]
