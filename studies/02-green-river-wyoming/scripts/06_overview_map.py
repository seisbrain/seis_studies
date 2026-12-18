# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Overview maps: regional stations and the district with mines, permit areas and ComCat events."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)

import pandas as pd
from common import plot_data, BOX, DATA, MINES, OUT, permit_polygons

ev = pd.read_csv(OUT / "comcat_events_classified.csv", parse_dates=["time"])
allc = pd.read_csv(DATA / "comcat" / "comcat.csv")
rows = [
    l.strip().split("|")
    for l in open(DATA / "stations" / "stations_look.txt")
    if not l.startswith("#")
]
st = pd.DataFrame(
    [(r[0], r[1], float(r[2]), float(r[3]), r[6][:10], r[7][:10]) for r in rows],
    columns=["network", "station", "latitude", "longitude", "start", "end"],
)
cur = st[(st.end == "") | (st.end >= "2024-01-01")]
cur = cur[~cur.network.isin(["NP", "RE", "YH"])]

loc = st[st.station.isin(["GAWY", "SVWY", "FMC", "BRWY"]) & (st.network == "UU")]
ex = allc[allc.type.isin(["mining explosion", "explosion", "quarry blast"])]


def station_points(df):
    return df[["longitude", "latitude", "network", "station"]].values


plot_data(
    "overview_map",
    box=BOX,
    stations=station_points(cur),
    local=station_points(loc),
    permits=permit_polygons(),
    mines=MINES[["longitude", "latitude", "name"]].values,
    events=ev.assign(year=ev.time.dt.year)[
        ["longitude", "latitude", "mag", "year", "id"]
    ].values,
    blasts=ex[["longitude", "latitude"]].values,
)
