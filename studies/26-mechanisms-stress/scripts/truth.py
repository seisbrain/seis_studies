# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The earthquakes of one draw as they are, and what is measured of them. Nothing comes from seis."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import rays  # noqa: E402
from seismograms import moment_tensor  # noqa: E402

_VP, _VS = np.array(case.LAYERS["vp"]), np.array(case.LAYERS["vs"])


def events(draw):
    """150 earthquakes: place (m east and north of the middle, depth), size, time and mechanism."""
    rng = np.random.default_rng([case.SEED, draw, 1])
    out = []
    for v in case.VOLUMES.itertuples():
        n = case.EVENTS_EACH
        strike, dip, rake = case.faults(rng, case.stress(v.shmax), n)
        mw = np.full(n, np.nan)  # known only where it matters, for the records
        mw[: case.LARGEST_EACH] = rng.uniform(*case.LARGEST, case.LARGEST_EACH)
        out.append(pd.DataFrame(dict(volume=v.volume, x=rng.uniform(v.x_min, v.x_max, n), y=rng.uniform(-case.HALF_LENGTH, case.HALF_LENGTH, n),
                                     depth=rng.uniform(*case.DEPTHS, n), strike=strike, dip=dip, rake=rake, mw=mw)))
    out = pd.concat(out, ignore_index=True)
    out.insert(0, "event", [f"e{i:03d}" for i in range(len(out))])
    out["time"] = case.START + np.arange(len(out)) * case.HOUR
    return out


def radiation(tensor, azimuth, takeoff):
    """The size of P (1 at most, positive: up at the station) and of S along a ray."""
    a, i = np.radians(azimuth), np.radians(takeoff)
    ray = np.array([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)])
    p = ray @ tensor @ ray
    return p, np.linalg.norm(tensor @ ray - p * ray)


def arrivals(table):
    """The first P wave of each event at each station: its ray, and the size of P and S along it."""
    rows = []
    for e in table.itertuples():
        tensor = moment_tensor(e.strike, e.dip, e.rake)
        at = np.searchsorted(case.LAYERS["depth_min"], e.depth, side="left") - 1
        for s in case.STATIONS.itertuples():
            east, north = s.x - e.x, s.y - e.y
            distance, azimuth = np.hypot(east, north), np.degrees(np.arctan2(east, north)) % 360
            takeoff, _, name = rays.first(case.LAYERS["depth_min"], case.LAYERS["vp"], e.depth, distance)
            p, sh = radiation(tensor, azimuth, takeoff)
            rows.append((e.event, s.station, distance, azimuth, takeoff, name, p, np.log10((_VP[at] / _VS[at]) ** 3 * sh / abs(p))))
    return pd.DataFrame(rows, columns=["event", "station", "distance", "azimuth", "takeoff", "wave", "p", "log_ratio"])


def reversed_station(draw):
    """The station whose vertical is reversed, one of the 12 that both networks have."""
    return case.STATIONS.station[np.random.default_rng([case.SEED, draw, 2]).integers(min(case.NETWORKS))]


def measured(draw, waves):
    """What an analyst reads: `polarity` (1, -1, or 0 where none is read) and log10 S/P."""
    rng = np.random.default_rng([case.SEED, draw, 3])
    n = len(waves)
    seen = waves.p + rng.normal(0, case.POLARITY_NOISE, n)
    read = (np.abs(seen) > case.UNREAD) & (rng.uniform(size=n) < case.PRESENT)
    sign = np.sign(seen) * np.where(rng.uniform(size=n) < case.FLIPPED, -1, 1)
    sign = sign * np.where(waves.station == reversed_station(draw), -1, 1)
    site = pd.Series(rng.normal(0, case.SITE_RATIO, len(case.STATIONS)), case.STATIONS.station)
    ratio = waves.log_ratio + waves.station.map(site) + rng.normal(0, case.RATIO_ERROR, n)
    return waves.assign(polarity=np.where(read, sign, 0).astype(int), measured_log_ratio=np.where(read, ratio, np.nan))


def located(draw, table):
    """The events where and when the user thinks they were."""
    rng = np.random.default_rng([case.SEED, draw, 4])
    off = rng.normal(0, case.PLACE_ERROR, (len(table), 3))
    late = rng.normal(0, case.TIME_ERROR, len(table))
    return table[["event", "volume"]].assign(x=table.x + off[:, 0], y=table.y + off[:, 1], depth=table.depth + off[:, 2],
                                             time=table.time + pd.to_timedelta(np.round(late, 3), unit="s"))
