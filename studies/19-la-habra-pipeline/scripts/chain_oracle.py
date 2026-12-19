# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The originals of the chain picks -> events -> locations, each on seis's own input of its stage, as
seis's oracle tests run them:

- `Octo`: PyOcto 0.2.2 on the stations, picks, travel-time tables and settings that seis's
  `octo.associate` passes to its core (`associate_arrays`): its front end (projection, tables,
  defaults) is seis's, its search PyOcto's;
- `hypoinverse`: Hypoinverse 1.41 (hyp2000) on the same catalog, through
  `seis.test.reference.hypoinverse.locate`, with `compare_locations` from seis's oracle test;
  `on_cards` gives seis the pick times Hypoinverse reads from the wrapper's phase cards (0.01 s), and
  `locate_on_files` every input as it read them.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest import mock
import math

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import seis.associate.octo as octo
import seis.associate.octo.core as octo_core
import seis.locate.hypoinverse.core as hypo_core
import seis.locate.hypoinverse.io as hypo_io
from seis.core.velocity import velocity_at
import seis.test.reference.hypoinverse as ref_hypo
import seis.test.reference.hypoinverse._fortran as ref_fortran
import seis.test.reference.hypoinverse.formats as ref_formats
import seis.test.reference.pyocto as ref_pyocto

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


class Octo:
    """seis's `octo.associate`, its core (`associate_arrays`) recorded (`record`) or replaced by
    PyOcto 0.2.2 on the same inputs (`pyocto`). Each call's inputs and outputs go to `calls`."""

    def __init__(self, workdir):
        self.workdir = Path(workdir)
        self.calls = []

    @contextmanager
    def _patched(self, core):
        models = []
        resolve = octo_core.resolve_model

        def resolve_model(model, station_ids=None, **kwargs):
            models.append((model, None if station_ids is None else list(station_ids), kwargs))
            return resolve(model, station_ids, **kwargs)

        def associate_arrays(*arrays, **kwargs):
            call = dict(arrays=arrays, kwargs=kwargs, source=models[0][0], ids=models[0][1],
                        resolve=models[0][2])
            call["out"] = core(call)
            self.calls.append(call)
            return call["out"]

        with mock.patch.object(octo_core, "resolve_model", resolve_model), \
                mock.patch.object(octo_core, "associate_arrays", associate_arrays):
            yield

    def record(self):
        original = octo_core.associate_arrays
        return self._patched(lambda call: original(*call["arrays"], **call["kwargs"]))

    def pyocto(self):
        return self._patched(self._pyocto)

    def _model(self, po, call):
        """PyOcto's model of the `TravelTimeModel` seis resolved: its table file (seis's eikonal
        table, PORTING.md difference 8) with the stations at the model's top velocities, or the
        directory of seis's station tables."""
        kw = call["kwargs"]
        model, source = kw["model"], call["source"]
        assert kw.get("location_model") in (None, model), "one model for association and location"
        tolerance = float(octo_core.DEFAULTS.value("tolerance", None))
        path = self.workdir / f"model{len(self.calls)}"
        if model.kind == "table":
            # seis's table of the model, built again as `resolve_model` built it (the same call of
            # `travel_time_table`, which `resolve_model` makes with the datum at sea level), and
            # checked against the model seis searched with on a grid of sources and stations.
            assert model.datum == 0.0, "PyOcto's tables start at sea level"
            r = call["resolve"]
            table = octo.travel_time_table(source, delta=float(octo_core.DEFAULTS.value("table_spacing", r["table_spacing"])),
                                           xdist=r["xdist"], zdist=r["zdist"],
                                           solver=octo_core.DEFAULTS.value("solver", r["solver"]))
            surface = [float(velocity_at(source, 0.0, phase)) for phase in "PS"]
            again = octo.TravelTimeModel.table(table, tolerance, surface_p_velocity=surface[0],
                                               surface_s_velocity=surface[1])
            x = np.linspace(0, r["xdist"] * 0.7, 15)
            zz = np.linspace(0, r["zdist"] * 0.9, 15)
            gx, gz = (np.ascontiguousarray(g.ravel()) for g in np.meshgrid(x, zz))
            for phase in "PS":
                for station_z in (-2000.0, 0.0):
                    a = model.travel_time(gx, gx * 0, gz, phase, 0.0, 0.0, station_z)
                    b = again.travel_time(gx, gx * 0, gz, phase, 0.0, 0.0, station_z)
                    assert np.array_equal(a, b, equal_nan=True), "not the table seis searched"
            table.write(str(path))
            return po.VelocityModel1D(path, tolerance, None, surface[0] / 1000, surface[1] / 1000)
        assert model.kind == "station_tables"
        path.mkdir(exist_ok=True)
        source.write(path)
        return po.StationSpecificVelocityModel1D(path, tolerance)

    def _pyocto(self, call):
        po = ref_pyocto.load()
        sx, sy, sz, seconds, station, phase = (np.asarray(a) for a in call["arrays"])
        kw = dict(call["kwargs"])
        settings = {k: v for k, v in kw.items() if k in octo_core._SETTINGS and v is not None}  # the core's
        assert not settings.get("legacy_pyocto"), "PyOcto has no legacy mode"
        settings.pop("legacy_pyocto", None)
        for k in ("min_node_size", "min_node_size_location"):
            if k in settings:
                settings[k] /= 1000
        assert kw.get("station_p_residual") is None and kw.get("station_s_residual") is None
        ids = np.asarray(call["ids"], dtype=object)
        stations = pd.DataFrame({"id": ids, "x": sx / 1000, "y": sy / 1000, "z": sz / 1000})
        rows = np.flatnonzero(station >= 0)
        picks = pd.DataFrame({"station": ids[station[rows]], "time": seconds[rows],
                              "phase": np.where(phase[rows] == 0, "P", "S")})
        km = lambda limits: tuple(float(v) / 1000 for v in limits)  # noqa: E731
        events, assignments = ref_pyocto.associate(
            picks, stations, self._model(po, call), n_threads=1, xlim=km(kw["xlim"]), ylim=km(kw["ylim"]),
            zlim=km(kw["zlim"]), time_before=float(kw["time_before"]), **settings)
        call["pyocto"] = dict(events=events, assignments=assignments, picks=picks, stations=stations)
        if not len(events):
            empty = np.array([], dtype=float)
            return dict(time=empty, x=empty, y=empty, z=empty, n_picks=np.array([], dtype=np.int64),
                        assignment_event=np.array([], dtype=np.int64), assignment_pick=np.array([], dtype=np.int64),
                        assignment_residual=empty)
        position = pd.Series(np.arange(len(events)), index=events["idx"].to_numpy())
        a = assignments.assign(event=position[assignments.event_idx].to_numpy()).sort_values(
            ["event", "pick_idx"], kind="stable")
        return dict(time=events.time.to_numpy(float), x=events.x.to_numpy(float) * 1000,
                    y=events.y.to_numpy(float) * 1000, z=events.z.to_numpy(float) * 1000,
                    n_picks=events.picks.to_numpy(np.int64), assignment_event=a.event.to_numpy(np.int64),
                    assignment_pick=rows[a.pick_idx.to_numpy()].astype(np.int64),
                    assignment_residual=a.residual.to_numpy(float))


def octo_events(out):
    """Events of `associate_arrays` output: time, x, y, z (m) and the set of their pick rows."""
    picks = pd.DataFrame({"event": out["assignment_event"], "pick": out["assignment_pick"]})
    sets = picks.groupby("event").pick.apply(frozenset)
    return pd.DataFrame({"time": out["time"], "x": out["x"], "y": out["y"], "z": out["z"],
                         "n_picks": out["n_picks"], "picks": [sets.get(i, frozenset()) for i in range(len(out["time"]))]})


def compare_octo(ours, theirs):
    """Events with the same picks, paired, and the largest differences of time (s) and place (m)."""
    a, b = octo_events(ours), octo_events(theirs)
    paired = a.reset_index().merge(b.reset_index(), on="picks", suffixes=("_a", "_b"))
    out = dict(seis_events=len(a), oracle_events=len(b), same_picks=len(paired),
               seis_assignments=int(len(ours["assignment_pick"])), oracle_assignments=int(len(theirs["assignment_pick"])))
    if len(paired):
        out.update(time=float((paired.time_a - paired.time_b).abs().max()),
                   horizontal=float(np.hypot(paired.x_a - paired.x_b, paired.y_a - paired.y_b).max()),
                   depth=float((paired.z_a - paired.z_b).abs().max()),
                   identical=int(((paired.time_a == paired.time_b) & (paired.x_a == paired.x_b)
                                  & (paired.y_a == paired.y_b) & (paired.z_a == paired.z_b)).sum()))
        res = pd.DataFrame({"event": ours["assignment_event"], "pick": ours["assignment_pick"],
                            "r": ours["assignment_residual"]}).merge(
            pd.DataFrame({"pick": theirs["assignment_pick"], "r": theirs["assignment_residual"]}), on="pick")
        out["residual"] = float((res.r_x - res.r_y).abs().max()) if len(res) else 0.0
    return out


def card_time(t):
    """The time Hypoinverse reads for a pick at `t` from the phase card seis's oracle wrapper writes
    (`seis.test.reference.hypoinverse.formats.PhaseLine`): the seconds after the minute, rounded to
    0.01 s by the same `implied` formatting."""
    base = ref_formats._base_minute(t)
    return base + int(ref_fortran.implied(t - base, 5, 2)) / 100


def on_cards(catalog):
    """`catalog` with every pick at its phase-card time (`card_time`)."""
    return catalog.replace(events=[e.replace(picks=[p.replace(time=card_time(p.time)) for p in e.picks])
                                   for e in catalog])


# What seis's arrays take from the files hyp2000 reads, by the kind of input.
FILE_INPUTS = dict(
    times=("pick_time",),
    trial=("trial_latitude", "trial_longitude", "trial_model_depth", "trial_origin_time"),
    model=("p_model", "s_model"),
    stations=("station_latitude", "station_longitude", "station_elevation"),
)


def file_inputs(workdir):
    """What hyp2000 read in `workdir`, as `hypo.locate_arrays` takes it: the pick times from the phase
    cards (0.01 s), the trial hypocentres from the archive headers (0.01 s, 0.01 minute, 0.01 km), the
    station coordinates (0.0001 minute, whole metres) and the CRH models (velocities to 0.01 km/s). These
    decimals are those seis's reference wrapper writes at the study's seis commit, not all of them the
    files' limit: a CRH velocity below 10 km/s could have three (`crh_three_decimals`)."""
    data, _ = hypo_io.read_inputs(Path(workdir) / "seis.sta", Path(workdir) / "seis.phs", trials="header")
    models = {f"{w}_model": hypo_io.read_crh(Path(workdir) / f"seis_{w}.crh")[1] for w in "ps"}
    return data | models


def locate_on_files(catalog, inventory, model, workdir, inputs=tuple(FILE_INPUTS), **settings):
    """`hypo.locate` with the arrays it passes to its core replaced by those hyp2000 read in `workdir`
    (`file_inputs`; `inputs` names the kinds to replace, and the others stay as seis has them).
    Returns the located catalog and the iterations of each event."""
    read = file_inputs(workdir)
    original, calls = hypo_core.locate_arrays, []

    def locate_arrays(**kw):
        for k in ("event_offsets", "pick_station", "pick_phase", "pick_weight_code"):
            assert np.array_equal(kw[k], read[k]), f"{k}: not the catalog the files were written from"
        assert np.abs(kw["pick_time"] - read["pick_time"]).max() <= 0.005 + 1e-6
        calls.append(original(**{**kw, **{k: read[k] for kind in inputs for k in FILE_INPUTS[kind] if k in kw}}))
        return calls[-1]

    with mock.patch.object(hypo_core, "locate_arrays", locate_arrays):
        located = hypo_core.locate(catalog, inventory, model, **settings)
    assert len(calls) == 1
    return located, [int(n) for n in calls[0]["iterations"]]


def arrivals_table(ours, theirs):
    """Per arrival of the events both programs located: residuals, weights and the event's RMS of
    each, and the residual in RMS units (where a reading sits on Hypoinverse's residual taper)."""
    rows = []
    for a, b in zip(ours, theirs, strict=True):
        o, r = a.preferred_origin(), b.preferred_origin()
        mine = {str(x.pick_id): x for x in o.arrivals}
        station = {str(q.resource_id): q.waveform_id.station_code for q in a.picks}
        for y in r.arrivals:
            x = mine[str(y.pick_id)]
            # Not the pick's id: seis makes a new random one on every run.
            rows.append(dict(event_id=str(a.resource_id), station=station[str(y.pick_id)],
                             phase=y.phase,
                             seis_residual=x.time_residual, oracle_residual=y.time_residual,
                             seis_weight=x.time_weight, oracle_weight=y.time_weight,
                             weight_difference=abs(x.time_weight - y.time_weight),
                             seis_rms=o.quality.standard_error, oracle_rms=r.quality.standard_error,
                             seis_residual_in_rms=abs(x.time_residual) / o.quality.standard_error))
    return pd.DataFrame(rows)


def hypoinverse(catalog, inventory, model, **settings):
    """Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR) on `catalog`, with seis's defaults."""
    return ref_hypo.locate(catalog, inventory, model, **settings)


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
        mine = {str(x.pick_id): x for x in o.arrivals}
        assert len(mine) == len(r.arrivals) > 0
        flips = 0
        for k in ("residual", "weight", "distance", "azimuth", "takeoff"):
            diff[k] = 0.0
        for y in r.arrivals:
            x = mine[str(y.pick_id)]
            assert x.phase == y.phase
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
