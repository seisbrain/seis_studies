# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The fault that this study met in locate.invert_velocity_model, repaired since, with made-up times: 60 events, 14 stations
near them and one 22 km away, where only every tenth event has an S pick. There S comes 1 s early; all other corrections
are 0.

Writes results/held_velocities.csv."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
import seis  # noqa: E402
from case import M_LAT  # noqa: E402
from others import PUBLISHED_MODEL  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import traveltime  # noqa: E402

EARLY = -1.0  # the S correction (s) of the far station

model = seis.LayeredModel(**PUBLISHED_MODEL[PUBLISHED_MODEL.depth_min < 7000])
rng = np.random.default_rng(0)
stations = pd.DataFrame({"network": "XX", "station": [f"S{i:02d}" for i in range(15)], "latitude": rng.uniform(-0.08, 0.08, 15),
                         "longitude": rng.uniform(-0.08, 0.08, 15), "elevation": 0.0})
stations.loc[14, ["latitude", "longitude"]] = [0.0, 0.2]
events = pd.DataFrame({"event_id": [f"e{i}" for i in range(60)], "time": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(60) * 600.0, unit="s"),
                       "latitude": rng.uniform(-0.06, 0.06, 60), "longitude": rng.uniform(-0.06, 0.06, 60), "depth": rng.uniform(2000, 8000, 60)})
picks = []
for i, e in enumerate(events.itertuples()):
    for s in stations.itertuples():
        for phase in "PS":
            if s.station != "S14" or phase == "P" or i % 10 == 0:
                far = np.hypot(e.latitude - s.latitude, e.longitude - s.longitude) * M_LAT
                seconds = traveltime.first_arrival(model, e.depth, far, phase).travel_time + rng.normal(0, 0.03)
                seconds += EARLY if s.station == "S14" and phase == "S" else 0.0
                picks.append((e.event_id, "XX", s.station, phase, e.time + pd.Timedelta(seconds=seconds)))
picks = pd.DataFrame(picks, columns=["event_id", "network", "station", "phase_hint", "time"])

rows = []
for name, options in (("held", {"vp_uncertainty": 0.0, "vs_uncertainty": 0.0}), ("free", {})):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = locate.invert_velocity_model({"events": events, "picks": picks}, stations, model, **options)
    there = found.fit.query("station == 'S14' and phase == 'S'")
    delay = found.delays.set_index("station").loc["S14"]
    rows.append({"velocities": name, "s_picks": len(there), "true_correction_s": EARLY, "s_correction_s": delay.s_delay,
                 "its_uncertainty_s": delay.s_delay_uncertainty, "median_s_residual_s": there.residual.median(), "warnings": len(caught)})
r.write(pd.DataFrame(rows), "held_velocities", 2)
