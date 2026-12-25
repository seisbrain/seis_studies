# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user of seis does with what they have: the calls of the study, all in one place.

HASH's and SATSI's options are seis's defaults, but for those named here with their reasons."""

import contextlib
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import seis.source.hash as hash  # noqa: E402
import seis.source.isola as isola  # noqa: E402
import seis.source.satsi as satsi  # noqa: E402
from seis import synthetic  # noqa: E402
from seis.core import EventTables  # noqa: E402

#: The moment tensors. `trial_depths` is one list for all events, so that one store serves them all, and
#: `search_radius` is twice the error of the epicentre, as seis's guide says.
TENSOR_OPTIONS = dict(frequency_min=case.BAND[0], frequency_max=case.BAND[1], window_length=1024 / case.RATE, trial_depths=np.arange(1e3, 20.1e3, 1e3))
TENSOR_WAYS = {"tensor": dict(search_radius=2e3), "tensor_below": {}}
#: seis states errors of a tensor only where it knows the noise. Its guide advises to measure it in the
#: records before the event, by default over four times the window.
STATED = dict(covariance="noise")
#: The stress of one volume: seis's defaults, and with the planes chosen by the stress, as its guide advises.
STRESS_WAYS = {"default": {}, "iterations": dict(choose_planes=True)}

#: The warnings of all calls, as (class, text): scripts/09_warnings.py looks whether they name the bad results.
CAUGHT = []


@contextlib.contextmanager
def caught():
    with warnings.catch_warnings(record=True) as kept:
        warnings.simplefilter("always")
        yield
    CAUGHT.extend((w.category.__name__, str(w.message)) for w in kept)


def model(layers):
    return seis.LayeredModel(**layers)


def station_table():
    lat, lon = case.to_latlon(case.STATIONS.x, case.STATIONS.y)
    return pd.DataFrame(dict(network="XX", station=case.STATIONS.station, latitude=lat, longitude=lon, elevation=0.0))


def catalog(located, picks=None):
    """The located events (event, x, y, depth, time) as seis reads them, with their polarities."""
    lat, lon = case.to_latlon(located.x, located.y)
    tables = dict(events=pd.DataFrame(dict(event_id=located.event)),
                  origins=pd.DataFrame(dict(event_id=located.event, time=located.time, latitude=lat, longitude=lon, depth=located.depth)))
    if picks is not None:
        p = picks[picks.polarity != 0]
        tables["picks"] = pd.DataFrame(dict(event_id=p.event, network="XX", station=p.station, channel="HHZ", phase_hint="P",
                                            time=p.event.map(located.set_index("event").time), polarity=np.where(p.polarity > 0, "positive", "negative")))
    return EventTables(**{k: t.reset_index(drop=True) for k, t in tables.items()})


def ratios(picks):
    p = picks[picks.measured_log_ratio.notna()]
    return pd.DataFrame(dict(event_id=p.event, network="XX", station=p.station, sp_ratio=10**p.measured_log_ratio))


def preferred(result, plane=""):
    """One row for each event with a mechanism: its planes, grade and stated plane uncertainty."""
    m = result.focal_mechanisms
    m = m[m.preferred.astype(bool)]
    out = pd.DataFrame(dict(event=m.event_id, strike=m.strike_1, dip=m.dip_1, rake=m.rake_1))
    if plane:
        out["quality"] = m.quality
        out["plane_uncertainty"] = [float(re.search(plane, " ".join(c))[1]) for c in m.comments]
    return out.reset_index(drop=True)


def mechanisms(located, picks, layers=case.TEXTBOOK, use_ratios=False, program=hash.focal_mechanisms):
    """HASH, with the angles of the rays computed in the user's model."""
    options = dict(sp_ratios=ratios(picks)) if use_ratios else {}
    with caught():
        out = program(catalog(located, picks), station_table(), model(layers), **options).catalog
    return preferred(out, r"fault plane uncertainty (\d+) deg")


def store(layers=case.TEXTBOOK):
    """The Green's functions of a model, the user's own by default, for all events: 1 to 20 km deep,
    0 to 80 km away: trial sources can lie under a station."""
    distance, depth = np.arange(0.0, 80.1e3, 1e3), TENSOR_OPTIONS["trial_depths"]
    return synthetic.compute_for_pairs(model(layers), distances=distance, source_depths=depth[:, None], frequency_max=case.BAND[1],
                                       sampling_rate=case.RATE, duration=60.0, components=synthetic.MOMENT_COMPONENTS)


def stream(record, event_time):
    """The records (station, component, time) of one event; `event_time` is the true origin time,
    `case.BEFORE` seconds after their start."""
    start = obspy.UTCDateTime(event_time.isoformat()) - case.BEFORE
    return obspy.Stream([obspy.Trace(record[j, k].astype(float), dict(network="XX", station=s, channel=f"HH{c}", sampling_rate=case.RATE, starttime=start))
                         for j, s in enumerate(case.STATIONS.station[: len(record)]) for k, c in enumerate("ZNE")])


def tensors(located, records, times, green, **options):
    """ISOLA's moment tensors. `records` and `times` are in the order of `located`. The stated errors
    are NaN unless `options` say how the noise is measured (`STATED`)."""
    waveforms = {e: stream(r, t) for e, r, t in zip(located.event, records, times)}
    with caught():
        out = isola.moment_tensors(catalog(located), station_table(), None, waveforms, store=green, **TENSOR_OPTIONS, **options).catalog
    rows = preferred(out).set_index("event")
    m = out.focal_mechanisms.set_index("event_id").loc[rows.index]
    names = ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp")
    tensor = [t[0].tensor for t in m.moment_tensor]
    for n in names:
        rows[n] = [getattr(t, n) for t in tensor]
        rows[f"{n}_error"] = np.array([getattr(t, f"{n}_errors").uncertainty for t in tensor], float)
    rows["variance_reduction"] = [t[0].variance_reduction for t in m.moment_tensor]
    rows["bootstrap_kagan"] = [float(re.search(r"bootstrap median Kagan angle ([\d.]+) deg", " ".join(c))[1]) for c in m.comments]
    centroid = out.origins[out.origins.origin_type == "centroid"].set_index("event_id").loc[rows.index]
    size = out.magnitudes.set_index("event_id").loc[rows.index]
    rows["depth"], rows["depth_error"] = centroid.depth, centroid.depth_uncertainty
    rows["mw"], rows["mw_error"] = size.magnitude, size.magnitude_uncertainty
    return rows.reset_index()


def stress(mechanisms, **options):
    """The stress of one volume, or None where the mechanisms determine none."""
    table = pd.DataFrame(dict(event_id=mechanisms.event, strike_1=mechanisms.strike, dip_1=mechanisms.dip, rake_1=mechanisms.rake))
    if len(table) < 3:
        return None
    with caught():
        try:
            return satsi.stress_tensor(dict(focal_mechanisms=table), **options)[0]
        except ValueError as error:
            if "do not determine a stress tensor" in str(error):  # fewer than three different ones
                return None
            raise


def stress_field(mechanisms, volume):
    """The stresses of both volumes at once, as neighbours; `volume` says where each event is."""
    table = pd.DataFrame(dict(event_id=mechanisms.event, strike_1=mechanisms.strike, dip_1=mechanisms.dip, rake_1=mechanisms.rake))
    with caught():
        out, _, _ = satsi.stress_field(dict(focal_mechanisms=table), groups=dict(zip(mechanisms.event, volume)), neighbors=[("west", "east")] if volume.nunique() == 2 else [])
    return {row["group"]: row for row in out.to_dict("records")}, out.attrs["damping"]
