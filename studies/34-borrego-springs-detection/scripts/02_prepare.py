# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records in the authors' band at 50 Hz, also reversed in time, and the two catalogs near the mainshock.

    python -I scripts/02_prepare.py [STATION ...]     (default: all stations, and the catalogs)

data/filtered/{quiet,before,days,reversed}/<station>.mseed and data/measured/{network.pkl,published.csv}, none of
them committed; results/stations.csv."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import seis  # noqa: E402
from case import (  # noqa: E402
    BAND, BEFORE, DATA, DAYS, DETECT, END, MEASURED, NEAREST, OUT, PLACE, QUIET, RATE, START, TEMPORARY, near, records)
from seis import core, io  # noqa: E402


def filtered(files):
    """The records joined, in the band, at RATE."""
    spool = seis.spool([str(f) for f in files]).chunk(time=None).pass_filter(time=BAND)
    out = []
    for patch in spool:
        factor = round(np.timedelta64(1, "s") / patch.get_coord("time").step / RATE)
        patch = patch.decimate(time=factor)
        out.append(patch.update(data=np.asarray(patch.data).astype(np.float32)))
    return out


def reversed_in_time(patch, begin, end):
    """The patch as if time ran backwards from `end` to `begin`: what was at begin + t is at end - t."""
    first = np.datetime64(begin) + (np.datetime64(end) - patch.get_coord("time").max())
    return seis.Patch.from_timeseries(np.asarray(patch.data)[:, ::-1].copy(), start=first, step=1 / RATE,
                                      channel=[str(s) for s in patch.get_array("seed_id")])


def write(patches, folder, station):
    folder = DATA / "filtered" / folder
    folder.mkdir(parents=True, exist_ok=True)
    seis.Spool(patches).write(str(folder / f"{station}.mseed"), "MSEED")


for station in sys.argv[1:] or [*NEAREST, *TEMPORARY]:
    day = lambda d, s=station: DATA / "records" / f"{d:%Y-%m-%d}" / f"{s}.mseed"  # noqa: E731
    if station in NEAREST:
        write(filtered([day(QUIET)]), "quiet", station)
    days = [p.select(time=(None, END)) for p in filtered([day(d) for d in DAYS])]
    write(days, "days", station)
    if station in DETECT:
        write(filtered([day(BEFORE)]), "before", station)
        write([reversed_in_time(p, START, END) for p in days], "reversed", station)
    print(station, "hours", [round(p.shape[-1] / RATE / 3600, 2) for p in days], flush=True)

if len(sys.argv) == 1:
    MEASURED.mkdir(parents=True, exist_ok=True)
    known = core.concat_tables([io.read_events(str(f)) for f in sorted((DATA / "network").glob("2016*.xml"))])
    origins = known.origins.query("preferred")
    known = known.select(origins.event_id[near(origins.latitude, origins.longitude) & (origins.time < END)])
    picks = known.picks[known.picks.station.isin([s.split(".")[1] for s in NEAREST])].sort_values("time", kind="stable")
    known = known.replace(picks=picks.drop_duplicates(["event_id", "station", "phase_hint"]), amplitudes=known.amplitudes[:0])
    (MEASURED / "network.pkl").write_bytes(pickle.dumps(known))

    names = "year month day hour minute second id latitude longitude depth magnitude m5 m95 template cc ratio relocated".split()
    tables = []
    for threshold, name in ((12.0, "qtm_final_12dev.hypo"), (9.5, "qtm_final_9.5dev.hypo")):
        t = pd.read_csv(DATA / "published" / name, sep=r"\s+", names=names, header=None)
        t["time"] = pd.to_datetime(t[["year", "month", "day"]]) + pd.to_timedelta(t.hour * 3600 + t.minute * 60 + t.second, "s")
        t = t[near(t.latitude, t.longitude) & (t.time < END)]
        tables.append(t.assign(list=threshold)[["list", "time", "id", "magnitude", "template", "ratio", "relocated"]])
    published = pd.concat(tables)
    own = known.events.event_id.str.extract(r"(\d+)$")[0].astype(int)
    published["network"] = published.id.isin(own)  # the network's events are in their lists as they are
    published["template_of_the_days"] = published.template.isin(own)
    published.to_csv(MEASURED / "published.csv", index=False)
    print(len(known.events), "events of the network;", published.groupby(["list", "network"]).size().to_dict())

    places = pd.concat([seis.read_inventory(str(DATA / "network" / f"stations_{n}.xml")).stations for n in ("nearest", "yn")])
    places = places.drop_duplicates(["network", "station"]).set_index(["network", "station"])
    rows = []
    for name in [*NEAREST, *TEMPORARY]:
        p = places.loc[tuple(name.split(".")[:2])]
        north, east = (p.latitude - PLACE[0]) * 111.2, (p.longitude - PLACE[1]) * 111.2 * np.cos(np.radians(PLACE[0]))
        hours = sum(q.shape[-1] for q in records("days", [name])) / 3 / RATE / 3600
        rows.append({"station": name, "use": "detection" if name in DETECT else "check", "latitude": p.latitude, "longitude": p.longitude,
                     "distance_km": round(float(np.hypot(north, east)), 1), "hours_of_records": round(hours, 1)})
    pd.DataFrame(rows).to_csv(OUT / "stations.csv", index=False)
    print(pd.DataFrame(rows).to_string())
