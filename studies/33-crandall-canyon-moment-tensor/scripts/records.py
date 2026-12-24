# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of an event as ground velocity: response removed, turned to north and east, at 4 samples/s."""
import numpy as np
import pandas as pd
import seis
import seis.waveform as wf
from case import BEFORE, DATA, EVENTS, RATE, STATIONS


def load(event_id):
    """The station table and the velocity of each station (m/s; station, Z N E, time), with the time of the
    samples in seconds after the origin. One of them is at the origin time, at every station."""
    origin = EVENTS.loc[event_id, "time"].to_datetime64()
    after = np.arange(-round((BEFORE - 120) * RATE), round(580 * RATE)) / RATE
    times = origin + (after * 1e9).astype("timedelta64[ns]")
    rows, data = [], []
    for code in STATIONS[event_id]:
        inventory = seis.read_inventory(DATA / "records" / event_id / f"{code}.xml")
        spool = seis.spool(DATA / "records" / event_id / f"{code}.mseed")
        velocity = spool.remove_response(
            inventory, output="VEL", pre_filt=(0.004, 0.008, 1.5, 1.9), water_level=None)
        aligned = seis.Spool([p.interpolate(time=times, method="lanczos").load() for p in velocity])
        turned = wf.rotate(aligned, "->ZNE", inventory=inventory)
        found = {name[-1]: samples for p in turned
                 for name, samples in zip(p.get_array("channel").to_pylist(), p.data, strict=True)}
        data.append([found[c] for c in "ZNE"])
        channel = inventory.channels.iloc[0]
        network, station = code.split(".")
        rows.append({"network": network, "station": station, "latitude": channel.latitude,
                     "longitude": channel.longitude, "elevation": channel.elevation})
    return pd.DataFrame(rows), np.array(data), after


def spool(stations, data, start):
    """Records (station, Z N E, time) from a time on, as seis takes them."""
    return seis.Spool([
        seis.Patch.from_timeseries(
            x, start=start, step=1 / RATE, units="m/s",
            channel=[f"{s.network}.{s.station}..BH{c}" for c in "ZNE"])
        for s, x in zip(stations.itertuples(), data, strict=True)])
