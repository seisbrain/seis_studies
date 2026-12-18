# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Show how repeated open epochs affect the receiver chosen for one pick."""
import pandas as pd
from seis.core.stations import StationLookup

rows = pd.DataFrame({
    "network": ["XY", "XY"],
    "station": ["STA", "STA"],
    "location": ["", ""],
    "channel": ["BHZ", "BHZ"],
    "latitude": [34.0, 34.0],
    "longitude": [-118.0, -117.0],
    "elevation": [0.0, 0.0],
})
for order in [rows, rows.iloc[::-1].reset_index(drop=True)]:
    receiver = StationLookup(order).get("XY", "STA", "", "BHZ")
    print(None if receiver is None else receiver.longitude)

