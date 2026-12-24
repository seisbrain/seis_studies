# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The first motion of the P wave at each station, up or down, against what the tensors say; and how many
double couples would move all these stations down. The inversion fits the same records at periods of 10 to 50 s, but
is not given these signs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seis

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import DATA, ELEMENTS, EVENTS, MODEL, OUT, STATIONS, matrix  # noqa: E402
from invert import catalog, distances  # noqa: E402
from others import TENSORS  # noqa: E402
from seis import pick, taup  # noqa: E402

EARLY, LATE = 3.0, 3.0  # s around the P time of the paper's model in which a pick counts
RANDOM = 100_000


def leaving(event_id, stations, depth):
    """The first P at each station: its travel time (s), and the direction in which it leaves the source."""
    rays = taup.travel_times(catalog(event_id, depth=depth), stations.assign(elevation=0.0), MODEL,
                             phases=["ttp"], datum=0.0)
    first = rays.sort_values("travel_time").drop_duplicates("station").set_index("station").loc[stations["station"]]
    angle, azimuth = np.radians(first["takeoff_angle"].to_numpy()), np.radians(distances(event_id, stations)[1])
    ray = np.stack([-np.cos(angle), -np.sin(angle) * np.cos(azimuth), np.sin(angle) * np.sin(azimuth)], axis=-1)
    return first["travel_time"].to_numpy(), np.degrees(angle), ray


def motion(m, ray):
    """P waves of a tensor along the rays: above 0 up."""
    return np.einsum("ri,ij,rj->r", ray, matrix(m), ray)


solutions = pd.read_csv(OUT / "solutions.csv").query("model == 0 and mode == 'full'").set_index("event_id")
draws = np.random.default_rng(5)
normal = draws.normal(size=(RANDOM, 3))  # earthquakes of every orientation alike: of the fault, and of the slip on it
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
slip = np.cross(normal, draws.normal(size=(RANDOM, 3)))
slip /= np.linalg.norm(slip, axis=1, keepdims=True)

rows, wiggles, chances = [], [], []
for event_id, event in EVENTS.iterrows():
    stations = pd.DataFrame([{"network": c[:2], "station": c[3:]} for c in STATIONS[event_id]])
    places = [seis.read_inventory(DATA / "records" / event_id / f"{c}.xml").channels.iloc[0] for c in STATIONS[event_id]]
    stations = stations.assign(latitude=[p.latitude for p in places], longitude=[p.longitude for p in places])
    travel, angle, ray = leaving(event_id, stations, event.depth)
    # the raw records from a minute before the origin time to a minute after the last P
    span = (event.time - pd.Timedelta(seconds=60), event.time + pd.Timedelta(seconds=140))
    raw = seis.Spool([
        seis.spool(DATA / "records" / event_id / f"{c}.mseed").select(channel="*Z", time=span)[0].load()
        for c in STATIONS[event_id]])
    found = pick.filterpicker(raw)
    expected = event.time + pd.to_timedelta(pd.Series(travel, index=stations["station"]), unit="s")
    after = (found["time"].dt.tz_localize(None) if found["time"].dt.tz is not None else found["time"])
    off = (after - found["station"].map(expected)).dt.total_seconds()
    found = found[(off > -EARLY) & (off < LATE)].drop_duplicates("station")
    found = pick.polarity(raw, pick.refine(raw, found), overwrite=True).set_index("station")
    away = distances(event_id, stations)[0]
    for s, station in enumerate(stations["station"]):
        row = {"event_id": event_id, "station": STATIONS[event_id][s], "distance": away[s], "angle": angle[s],
               "seen": found["polarity"].get(station, "no pick")}
        for name, m in {"paper": TENSORS[event_id], "seis": solutions.loc[event_id, ELEMENTS].to_numpy(float)}.items():
            row[name] = "positive" if motion(m, ray)[s] > 0 else "negative"
        rows.append(row)
        if station in found.index:
            onset = found["time"][station]
            onset = onset.tz_localize(None) if onset.tzinfo is not None else onset
            patch = raw.select(station=station)[0]
            t = (patch.get_array("time") - onset.to_datetime64()) / np.timedelta64(1, "s")
            near = (t > -1.0) & (t < 0.8)
            x = patch.data.ravel()[near].astype(float)
            x -= np.median(x[t[near] < -0.1])
            wiggles.append(pd.DataFrame({"event_id": event_id, "station": row["station"], "distance": away[s] / 1000,
                                         "time": t[near], "value": x}))
    # earthquakes of any orientation at this place: which share moves the stations with a reading down?
    read = np.isin(stations["station"], [r["station"][3:] for r in rows if r["event_id"] == event_id
                                         and r["seen"] in ("positive", "negative")])
    for depth in (1000.0, 9000.0):
        ray = leaving(event_id, stations, depth)[2][read]
        down = ((normal @ ray.T) * (slip @ ray.T) < 0).all(axis=1)
        # the plunge of the pressure axis: 0 degrees level, as in pure strike-slip and thrust faults, 90 straight down
        plunge = np.degrees(np.arcsin(np.abs(normal - slip)[:, 0] / np.sqrt(2)))
        chances.append({"event_id": event_id, "depth": depth, "stations": int(read.sum()),
                        "all_down": 100 * down.mean(), "all_down_of_steep_axes": 100 * down[plunge > 60].mean(),
                        "least_plunge": plunge[down].min() if down.any() else np.nan})  # steep: above 60 degrees

pd.DataFrame(rows).to_csv(OUT / "first_motions.csv", index=False)
pd.DataFrame(chances).to_csv(OUT / "all_down.csv", index=False)
(DATA / "derived").mkdir(exist_ok=True)
pd.concat(wiggles).to_csv(DATA / "derived" / "first_motions.csv", index=False)
