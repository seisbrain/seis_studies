# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user does with the records, by the guides of seis and with its default settings.

    triggers(raw, inventory, model)          picks, association, locations, ML: the first catalog
    detected(known, records, before, ...)    more events by detection with the known ones
    relocated(catalog, times, ...)           HypoDD with correlation times

A setting that is not a default is one that a guide of seis gave on 25 December 2026, with its page named
beside it.
"""

import pandas as pd

import seis
import seis.associate.octo as octo
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.waveform as wf
from seis import detect, pick, source

BAND = (1.0, 10.0)  # Hz: "Subspace detection"


def user_model(layers, vp_vs):
    return seis.LayeredModel(**layers, vs=layers["vp"] / vp_vs)


def triggers(raw, inventory, model, **options):
    """Events with locations and ML, and all picks, with the settings of "Classic pickers"."""
    picks = pd.concat([picked(raw.select(station=s), **options) for s in stations(inventory)], ignore_index=True)
    located = hypo.locate(octo.associate(picks, inventory, model).catalog, inventory, model).catalog
    return with_ml(located, raw, inventory), picks


def stations(inventory):
    return inventory.stations["station"].unique()


def picked(raw, filtered_onsets=True):
    """The P and S picks of a station. Without `filtered_onsets` the last two steps, AR-AIC and `refine`,
    get the raw records (08_raw_records.py)."""
    joined = raw.chunk(time=None)
    band = joined.detrend("time").taper(time=(1.0, "s")).pass_filter(time=(2.0, 20.0), zerophase=False).load()
    found = pick.filterpicker(band)
    records = band if filtered_onsets else joined.load()
    before, after = pd.Timedelta("10s"), pd.Timedelta("30s")
    windows = seis.Spool([
        window for p in found.itertuples()
        for window in records.select(network=p.network, station=p.station, time=(p.time - before, p.time + after))])
    picks = pick.ar_aic(windows).drop_duplicates(["network", "station", "phase_hint", "time"])
    return pick.refine(records, picks)


def with_ml(located, raw, inventory):
    """Local magnitudes, those of fewer than three stations left out ("Source parameters and magnitudes").
    That page turns the water level off, which changes nothing here, as the response is flat."""
    horizontal = raw.select(channel="HH[NE]").chunk(time=None).load()
    origin, minute = located.origins["time"][located.origins["preferred"]], pd.Timedelta("60s")
    windows = seis.Spool([part for t in origin for part in horizontal.select(time=(t - minute, t + minute))])
    moved = windows.remove_response(inventory, output="VEL", pre_filt=(0.15, 0.3, 16, 19), water_level=60)
    sized = source.local_magnitudes(located, inventory, source.wood_anderson(moved)).catalog
    few = sized.magnitudes.query("station_count < 3")["event_id"]
    return without_magnitudes(sized, few)


def without_magnitudes(tables, events):
    keep = ~tables.magnitudes["event_id"].isin(events)
    lost = tables.events["event_id"].isin(events)
    return tables.replace(
        magnitudes=tables.magnitudes[keep],
        events=tables.events.assign(preferred_magnitude_id=tables.events["preferred_magnitude_id"].where(~lost, None)))


def well_located(tables):
    """The events of grade A or B ("Hypoinverse": read the results), as known ones for detection."""
    grade = hypo.origin_table(tables).query("preferred")
    return tables.select(grade["event_id"][grade["quality"].isin(["A", "B"])].tolist())


def filtered(raw):
    """The records that detection and correlation take; seis reads them a part at a time."""
    return raw.chunk(time=None).pass_filter(time=BAND)


def detected(known, records, before, false_alarm_rate=1.0, **options):
    """The known events and the new ones ("Subspace detection"); `records` and `before`, those of a quiet
    day, are filtered."""
    detectors = detect.make_detectors(known, records, pre=1.0, post=8.0, **options)
    detectors = detect.set_thresholds(detectors, before, false_alarm_rate=false_alarm_rate)
    detections = detect.scan(records, detectors)
    return detect.associate(detections, known, min_stations=3).catalog, detections, detectors


def differential_times(catalog, records):
    """All times of the correlation, those that are better than noise, and the limits of these: for P and
    for S the correlation that noise gives in one of a hundred cases ("Subspace detection": relocate them)."""
    times = wf.correlation_differential_times(catalog, records)
    origin = catalog.origins[catalog.origins["preferred"]].set_index("event_id")["time"]
    early = catalog.picks["event_id"].map(origin) - pd.Timedelta(3, "s")
    noise = wf.correlation_differential_times(catalog.replace(picks=catalog.picks.assign(time=early)), records)
    limit = noise.groupby("phase")["cc"].quantile(0.99)
    return times, times[times["cc"] >= times["phase"].map(limit)], limit


def relocated(catalog, times, inventory, model, **options):
    """With SVD, the default, up to 200 events in a cluster. Of more it is an error, which says to take
    LSQR ("HypoDD": more than 200 events). Its damping stays at the default, with which the condition
    number is above the 40 to 80 of the guide (results/runs.csv)."""
    try:
        return hdd.relocate(catalog, inventory, model, differential_times=times, **options).catalog
    except ValueError as error:
        if 'solver="lsqr"' not in str(error):
            raise
        return hdd.relocate(catalog, inventory, model, differential_times=times, solver="lsqr", **options).catalog


def rows(tables):
    """One row for each event: the preferred origin and magnitude."""
    o = tables.origins[tables.origins["preferred"]]
    o = o[["event_id", "time", "latitude", "longitude", "depth", "horizontal_uncertainty", "depth_uncertainty",
           "method_id", "associated_station_count"]]
    m = tables.magnitudes
    m = m[m["preferred"]] if "preferred" in m and len(m) else m
    out = o.merge(m[["event_id", "magnitude", "magnitude_uncertainty"]], on="event_id", how="left").sort_values("time", ignore_index=True)
    return out.assign(magnitude=out["magnitude"].astype(float), depth=out["depth"].astype(float))
