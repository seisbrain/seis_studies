# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Overview map: SCSN catalog, stations, Quaternary faults (CGS), 2019 ruptures (historic traces)."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import pandas as pd
from seis import core
from common import ROOT, geology, inventory, plot_data

wide = pd.read_csv(ROOT / "data/comcat_wide.csv")
wide = wide[wide.type == "earthquake"]
box = pd.read_csv(ROOT / "data/comcat.csv")
box = box[box.type == "earthquake"]
st = core.channel_table(inventory()).drop_duplicates(["network", "station"])

plot_data(
    "overview_map",
    wide=wide[["longitude", "latitude"]].values,
    events=box[["longitude", "latitude", "mag", "depth"]].values,
    stations=st[["longitude", "latitude", "station"]].values,
    **geology(False),
)
