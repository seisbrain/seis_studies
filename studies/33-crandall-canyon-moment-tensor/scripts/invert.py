# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The one call of seis's ISOLA, the Green's functions it takes, and the numbers of a tensor's shape."""
import re
import warnings

import numpy as np
import pandas as pd
import seis.io as sio
import seis.source.isola as isola
from case import BAND, DATA, DEPTHS, ELEMENTS, EVENTS, RATE, WINDOW, faster, matrix
from seis import core, greens
from seis.core import geo
from seis.exceptions import GreensStoreError

FLAT = {"datum": 0.0, "receiver_depth": 0.0}  # one flat model for all stations, as in the paper


def tensors(catalog, stations, records, store, depths=DEPTHS, mode="full", errors=False, model=None, settings=FLAT,
            run=isola.moment_tensors, **options):
    """One row for each event of the catalog: the tensor that fits best, its depth, time and fit. `errors`
    asks for the stated ones and the bootstrap; `run` can be `isola.legacy.moment_tensors`. The warnings of
    seis are in `attrs`."""
    options = {"n_bootstrap": 100 if errors else 0, **options}
    settings = settings | ({} if errors else {"n_samples": 2})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run(
            catalog, stations, model, records, store=store, trial_depths=depths, window_length=WINDOW,
            mode=mode, settings=settings, **BAND, **options)
    rows = []
    centroids = out.origins[out.origins["origin_type"] == "centroid"].set_index("event_id")
    magnitudes = out.magnitudes.set_index("event_id")
    for event_id, (mt,), (comment,) in out.focal_mechanisms[["event_id", "moment_tensor", "comments"]].itertuples(
            index=False):
        m = [getattr(mt.tensor, name) for name in ELEMENTS]
        rows.append({
            "event_id": event_id, "depth": centroids.loc[event_id, "depth"],
            "shift": float(re.search(r"time shift (\S+) s", comment)[1]), **dict(zip(ELEMENTS, m, strict=True)),
            **shape(m), "mw": magnitudes.loc[event_id, "mag"], "double_couple": mt.double_couple,
            "fit": mt.variance_reduction,
            **({"mw_error": magnitudes.loc[event_id, "mag_uncertainty"],
                "depth_error": centroids.loc[event_id, "depth_uncertainty"],
                **{f"{n}_error": getattr(mt.tensor, f"{n}_errors").uncertainty for n in ELEMENTS},
                "comment": comment} if errors else {}),
        })
    table = pd.DataFrame(rows)
    table.attrs["warnings"] = [f"{type(w.message).__name__}: {w.message}" for w in caught]
    return table


def shape(m):
    """Where a tensor is on the source-type diagram (Hudson and others, 1989, as in the paper's equations 1
    and 2): `k`, the share of the volume change, -1 closing, and `t`, -2 epsilon. And the largest of its
    three principal values, in shares of the largest size: below 0 the first motion is down everywhere."""
    values = np.linalg.eigvalsh(matrix(m))
    mean = values.mean()
    rest = np.array(sorted(values - mean, key=abs))
    return {"k": mean / (abs(mean) + abs(rest[2])), "t": 2 * rest[0] / abs(rest[2]),
            "m0_bowers_hudson": abs(mean) + abs(rest[2]), "highest": values[2] / abs(values).max()}


def angle(a, b):
    """The angle (degrees) between two tensors, as between two vectors: 0 for the same pattern, whatever its size."""
    a, b = matrix(a), matrix(b)
    return np.degrees(np.arccos((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)))


def distances(event_id, stations):
    """Distance (m), azimuth from the event and azimuth back to it (degrees) of the stations."""
    event = EVENTS.loc[event_id]
    return geo.gps2dist_azimuth(event.latitude, event.longitude, stations["latitude"], stations["longitude"])


def green(event_id, stations, change=0.0):
    """The Green's functions from the event to its stations at all trial depths, in the paper's model with its
    velocities changed by a share. Computed once, then read from data/derived/."""
    path = DATA / "derived" / f"greens-{event_id}{100 * change:+.0f}.zarr"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        model, away = faster(change), distances(event_id, stations)[0]
        wanted = {"sampling_rate": RATE, "duration": WINDOW + 20.0, "components": greens.MOMENT_COMPONENTS}
        try:
            store = greens.compute_for_pairs(
                model, distances=away[:, None], source_depths=np.array(DEPTHS)[None],
                max_frequency=BAND["freqmax"], **wanted)
        except GreensStoreError:  # too much for one request: one for each depth, all with the band and the lead of the whole
            store = greens.concat([
                greens.hspec96.compute(model, distances=np.unique(away), source_depths=[depth], receiver_depths=[0.0],
                                       max_frequency=4 * BAND["freqmax"], lead=1 / BAND["freqmax"], **wanted)
                for depth in DEPTHS])
        sio.write_greens(store, path)
    return sio.read_greens(path)


def elements(event_id, stations, depth, change=0.0, before=0):
    """The velocity (m/s) at each station from each element of 1 N m (station, Z N E, element, time), at the times of
    the records: `before` samples ahead of the origin time and the window after it. The computed displacement is
    not quite 0 where a trace begins, some seconds before the P wave: its first value is kept before that."""
    event = EVENTS.loc[event_id]
    patch = greens.basis_seismograms(
        green(event_id, stations, change), (event.latitude, event.longitude, depth), stations,
        quantity="displacement", elements=["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"], **FLAT)
    times = np.arange(-before - 1, round(WINDOW * RATE) + 1) / RATE  # one more at each end for the differences
    moved = np.zeros((*patch.shape[:3], len(times)))
    for s, begin in enumerate(patch.get_array("t0")):
        own = begin + np.arange(patch.shape[-1]) / RATE
        for c, e in np.ndindex(patch.shape[1:3]):
            moved[s, c, e] = np.interp(times, own, patch.data[s, c, e])
    return (moved[..., 2:] - moved[..., :-2]) * RATE / 2


def catalog(event_id, names=None, depth=None):
    """The event, or as many copies of it as there are names."""
    event = EVENTS.loc[event_id]
    return core.EventTables(events=pd.DataFrame({"event_id": names or [event_id]}).assign(
        time=event["time"], latitude=event.latitude, longitude=event.longitude,
        depth=event.depth if depth is None else depth))
