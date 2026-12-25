# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locations of seis and of Hypoinverse 1.41 compared as seis's oracle test compares them."""

from __future__ import annotations

import math

import pandas as pd
from obspy.geodetics import gps2dist_azimuth

# The tolerances of seis's Hypoinverse oracle test (tests/oracle_tests/test_hypoinverse.py): a few
# units of the archive file the reference reads (0.01 s, 0.01 minute, 0.01 km, whole degrees).
HYPO_TOLERANCE = dict(horizontal=50.0, depth=100.0, time=0.015, rms=0.011, gap=2.0, error=30.0,
                      residual=0.025, weight=0.01, distance=100.0, azimuth=1.5, takeoff=2.0)
# The weight tolerance of seis-hypoinverse's own differential tests (crates/seis-hypoinverse/PORTING.md,
# "Tolerances"): "archive precision 0.01; weights on the residual taper change by up to about 5 per
# 0.01 s of residual, after normalization" (default mode; 0.02 in legacy mode).
WEIGHT_TOLERANCE = dict(default=0.04, legacy=0.02)
# seis's default residual_weighting (Hypoinverse's RMS command): weights taper from 1.5 to 3 times
# the RMS, which is at least 0.16 s. A reading there moves every weight of its event, which are
# normalized together, so the exception holds for the events with a reading on the taper.
RESIDUAL_TAPER = (1.5, 3.0, 0.16)
# The oracle test's limits beyond HYPO_TOLERANCE: the azimuthal gap in legacy mode (whole degrees in both),
# and the share of the arrivals whose ray may change between up and down at about the same time.
LEGACY_GAP, FLIPS = 1.0, 0.02
ORIGIN = ("horizontal", "depth", "time", "rms")  # an origin's quantities in HYPO_TOLERANCE


def by_station(event):
    """The arrivals of an event's preferred origin, by station and phase."""
    station = {str(p.resource_id): p.waveform_id.station_code for p in event.picks}
    return {(station[str(x.pick_id)], x.phase): x for x in event.preferred_origin().arrivals}


def compare_locations(ours, theirs, legacy=False):
    """`compare` of seis's oracle test (test_hypoinverse.py): per event a row with the largest
    difference of each quantity, and in all the largest of each and the arrivals compared. An event is
    `within` if both programs located it and every quantity is within the test's tolerance
    (HYPO_TOLERANCE; the gap LEGACY_GAP in legacy mode), except that in an event with a reading on
    the residual taper the weights may differ by as much as seis-hypoinverse's own differential tests
    allow there (WEIGHT_TOLERANCE); `origin_within` takes the origin's quantities alone (ORIGIN), and an
    origin is `as_printed` if those are the same to hyp2000's print (0.01 minute, 10 m, 0.01 s). The
    verdict also needs at most FLIPS of the arrivals to change between up and down rays."""
    tolerance = HYPO_TOLERANCE | (dict(gap=LEGACY_GAP) if legacy else {})
    on_taper_weight = WEIGHT_TOLERANCE["legacy" if legacy else "default"]
    start, end, floor = RESIDUAL_TAPER
    rows = []
    for a, b in zip(ours, theirs, strict=True):
        assert a.resource_id == b.resource_id
        o, r = a.preferred_origin(), b.preferred_origin()
        located = [x is not None and x.method_id is not None and x.method_id.id.endswith("hypoinverse")
                   for x in (o, r)]
        row = dict(event_id=str(a.resource_id), seis_located=located[0], oracle_located=located[1])
        if not all(located):
            rows.append(row | dict(within=False, origin_within=False, as_printed=False, failed="located", flips=0, arrivals=0))
            continue
        diff = dict(horizontal=gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)[0],
                    depth=abs(o.depth - r.depth), time=abs(o.time - r.time),
                    rms=abs(o.quality.standard_error - r.quality.standard_error),
                    gap=abs(o.quality.azimuthal_gap - r.quality.azimuthal_gap))
        errors, held = [0.0], False
        for x, y in ((o.origin_uncertainty.horizontal_uncertainty, r.origin_uncertainty.horizontal_uncertainty),
                     (o.depth_errors.uncertainty, r.depth_errors.uncertainty)):
            if (x is None) != (y is None):  # a depth held by one program only has no uncertainty there
                held = True
            elif x is not None:
                errors.append(max(abs(x - y) - 0.05 * y, 0.0))
        diff["error"] = max(errors)
        mine, other = by_station(a), by_station(b)
        assert mine.keys() == other.keys() and len(o.arrivals) == len(mine) == len(r.arrivals) > 0
        flips = 0
        for k in ("residual", "weight", "distance", "azimuth", "takeoff"):
            diff[k] = 0.0
        for key, y in other.items():
            x = mine[key]
            diff["residual"] = max(diff["residual"], abs(x.time_residual - y.time_residual))
            diff["weight"] = max(diff["weight"], abs(x.time_weight - y.time_weight))
            diff["distance"] = max(diff["distance"], abs(x.distance - y.distance) * 111190.0)
            diff["azimuth"] = max(diff["azimuth"], abs((x.azimuth - y.azimuth + 180) % 360 - 180))
            dt = abs(x.takeoff_angle - y.takeoff_angle)
            straddle = (x.takeoff_angle - 90) * (y.takeoff_angle - 90) < 0
            if dt > tolerance["takeoff"] and straddle and abs(x.time_residual - y.time_residual) < 0.02:
                flips += 1
            else:
                diff["takeoff"] = max(diff["takeoff"], dt)
        assert all(math.isfinite(v) for v in diff.values())
        on_taper = any(start <= abs(x.time_residual) / max(q.quality.standard_error, floor) <= end
                       for q in (o, r) for x in q.arrivals)
        limits = tolerance | (dict(weight=on_taper_weight) if on_taper else {})
        half = 0.5 + 1e-6  # of the last digit printed
        as_printed = (max(abs(o.latitude - r.latitude), abs(o.longitude - r.longitude)) <= half / 6000
                      and diff["depth"] <= half * 10 and diff["time"] <= half * 0.01 and diff["rms"] <= half * 0.01)
        failed = [k for k, v in diff.items() if v > limits[k] or (k == "error" and held)]
        rows.append(row | diff | dict(
            within=not failed, origin_within=not set(failed) & set(ORIGIN), as_printed=as_printed, failed=" ".join(failed), flips=flips,
            arrivals=len(r.arrivals), on_residual_taper=on_taper, depth_held_by_one=held,
            seis_latitude=o.latitude, seis_longitude=o.longitude,
            seis_depth=o.depth, seis_time=str(o.time), oracle_latitude=r.latitude, oracle_longitude=r.longitude,
            oracle_depth=r.depth, oracle_time=str(r.time), seis_rms=o.quality.standard_error,
            oracle_rms=r.quality.standard_error))
    rows = pd.DataFrame(rows)
    failed = {k: int(rows.failed.str.split().map(lambda x, k=k: k in x).sum()) for k in ("located", *HYPO_TOLERANCE)}
    flips, arrivals = int(rows.flips.sum()), int(rows.arrivals.sum())
    beyond = [k for k, n in failed.items() if n] + (["up and down rays"] if flips > FLIPS * arrivals else [])
    both = rows[rows.seis_located & rows.oracle_located]
    return rows, dict(events=len(rows), located_by_both=len(both), events_within=int(rows.within.sum()),
                      origins_within=int(rows.origin_within.sum()), origins_as_printed=int(rows.as_printed.sum()),
                      events_beyond=failed,
                      largest={k: float(both[k].max()) for k in HYPO_TOLERANCE},
                      median={k: float(both[k].median()) for k in ORIGIN}, tolerance=tolerance,
                      weight_tolerance_on_the_residual_taper=on_taper_weight, arrivals=arrivals, flips=flips,
                      flips_tolerance=FLIPS * arrivals,
                      verdict="agrees within tolerance" if not beyond else "differs: not explained (beyond the oracle "
                              "test's limits in " + ", ".join(beyond) + ")")
