# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The originals of the chain records -> picks -> events -> locations, each on seis's own input
of its stage, as seis's oracle tests run them:

- `obspy_velocity`, `obspy_bandpass`: ObsPy 1.5.2's detrend, taper, remove_response and bandpass;
- `filterpicker`: filterpicker 1.1.0, M. Bagagli's NumPy reimplementation of FilterPicker (Lomax
  et al., 2012; not Lomax's own program), through `seis.test.reference.pick.filterpicker110`;
- `Octo`: PyOcto 0.2.2 on the stations, picks, travel-time tables and settings that seis's
  `octo.associate` passes to its core (`associate_arrays`): its front end (projection, tables,
  defaults) is seis's, its search PyOcto's;
- `hypoinverse`: Hypoinverse 1.41 (hyp2000) on the same catalog, through
  `seis.test.reference.hypoinverse.locate`, with `compare_locations` from seis's oracle test;
  `on_cards` gives seis the pick times Hypoinverse reads from the wrapper's phase cards (0.01 s),
  `locate_on_files` every input as Hypoinverse reads it (the trial and the model too).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest import mock
import itertools
import math
import shutil
import tempfile

import numpy as np
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import seis.associate.octo as octo
import seis.associate.octo.core as octo_core
from seis import pick
from seis.core.velocity import velocity_at
import seis.test.reference.hypoinverse as ref_hypo
import seis.test.reference.hypoinverse._fortran as ref_fortran
import seis.test.reference.hypoinverse.core as ref_core
import seis.test.reference.hypoinverse.formats as ref_formats
import seis.locate.hypoinverse.core as hypo_core
import seis.locate.hypoinverse.io as hypo_io
from seis.locate.hypoinverse import origin_table
import seis.test.reference.pick as ref_pick
import seis.test.reference.pyocto as ref_pyocto
from seis.test.reference._programs import run_program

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
# Hypoinverse reads pick times to 0.01 s from the phase cards the wrapper writes, so a location on
# seis's own pick times is compared on another input; the verdict is the one on every input as read.
SEIS_TIMES = ("seis's own pick times, which Hypoinverse reads to 0.01 s from its phase cards: not the same "
              "input, so no verdict; the stage's verdict is that on every input as Hypoinverse read it")


def location_verdict(summary, legacy=False):
    """The verdict of a location comparison (that of the stage is on every input as hyp2000 read it,
    `files_verdict`): the limits of seis's Python oracle test (HYPO_TOLERANCE, LEGACY_GAP, FLIPS), except
    that in an event with a reading on the residual taper the weights may differ by as much as
    seis-hypoinverse's own differential tests allow there (WEIGHT_TOLERANCE)."""
    taper = WEIGHT_TOLERANCE["legacy" if legacy else "default"]
    excused = (summary["worst"]["weight"] <= taper
               and summary["weight_off_taper"] <= HYPO_TOLERANCE["weight"])
    failed = [k for k, ok in summary["within"].items() if not ok and not (k == "weight" and excused)]
    if legacy and summary["worst"]["gap"] > LEGACY_GAP and "gap" not in failed:
        failed.append("gap")
    if summary["flips"] > FLIPS * summary["arrivals"]:
        failed.append("up and down rays")
    return ("agrees within tolerance" if not failed
            else "differs: not explained (outside the oracle test's tolerances in " + ", ".join(failed) + ")")


def compare_traces(ours, theirs):
    """Per trace: samples, identical samples and the largest difference relative to the peak."""
    rows = []
    for a, b in zip(ours, theirs, strict=True):
        assert a.id == b.id and a.stats.starttime == b.stats.starttime and len(a) == len(b)
        x, y = np.asarray(a.data, dtype=float), np.asarray(b.data, dtype=float)
        d = np.abs(x - y)
        rows.append(dict(id=a.id, start=str(a.stats.starttime), samples=len(x), identical=int((d == 0).sum()),
                         relative=float(d.max() / np.abs(y).max())))
    return pd.DataFrame(rows)


def obspy_velocity(raw: obspy.Stream, inventory, response: dict) -> obspy.Stream:
    """The study's `preprocess` in ObsPy: linear detrend, a 5% Hann taper of at most 1 s, and
    `remove_response` with the study's settings, on a copy."""
    st = raw.copy()
    st.detrend("linear")
    st.taper(0.05, max_length=1)
    st.remove_response(inventory=inventory, **response)
    return st


def as_obspy(stream) -> obspy.Stream:
    """seis's traces as ObsPy traces (copies of the data, the same header codes and times)."""
    return obspy.Stream([obspy.Trace(np.array(tr.data, dtype=float), header=dict(
        network=tr.stats.network, station=tr.stats.station, location=tr.stats.location,
        channel=tr.stats.channel, starttime=tr.stats.starttime, sampling_rate=tr.stats.sampling_rate))
        for tr in stream])


def obspy_bandpass(stream, **band) -> obspy.Stream:
    """ObsPy's `filter("bandpass", ...)` of seis's traces."""
    st = as_obspy(stream)
    st.filter("bandpass", **band)
    return st


def _times(tr, index):
    """seis's pick times (`seis.pick.core._times`): the start in ns plus the rounded offset."""
    offset = np.round(np.asarray(index, dtype=np.float64) * (1e9 / tr.stats.sampling_rate))
    return (tr.stats.starttime.ns + offset.astype(np.int64)).astype("datetime64[ns]")


def filterpicker(stream):
    """seis's FilterPicker (default and `legacy_filterpicker110=True`) and filterpicker 1.1.0 on
    every trace of `stream` (seis's defaults; 1.1.0 with the same settings): one row per pick and
    source, with its sample, time, uncertainty and band."""
    rows = []
    for tr in stream:
        x = np.ascontiguousarray(tr.data, dtype=np.float64)
        rate = tr.stats.sampling_rate
        theirs, _ = ref_pick.filterpicker110(x, rate)
        runs = dict(seis=pick.filterpicker_arrays(x, rate),
                    seis_legacy=pick.filterpicker_arrays(x, rate, legacy_filterpicker110=True),
                    filterpicker110=theirs)
        for source, r in runs.items():
            for i, t, u, b in zip(r["index"], _times(tr, r["index"]), r["uncertainty"], r["band"], strict=True):
                rows.append(dict(id=tr.id, network=tr.stats.network, station=tr.stats.station,
                                 location=tr.stats.location, channel=tr.stats.channel, source=source,
                                 index=int(i), time=t, uncertainty=float(u), band=int(b), rate=rate))
    return pd.DataFrame(rows)


def compare_picks(table, a, b):
    """Picks of sources `a` and `b`, paired by channel and time (the same sample of the same trace;
    a channel can have several traces)."""
    x = table[table.source == a].set_index(["id", "time"])
    y = table[table.source == b].set_index(["id", "time"])
    assert x.index.is_unique and y.index.is_unique
    both = x.merge(y, left_index=True, right_index=True, suffixes=("_a", "_b"))
    uncertainty = (both.uncertainty_a - both.uncertainty_b).abs() / both.uncertainty_b
    bands = both.band_a != both.band_b
    other = both.uncertainty_a != both.uncertainty_b
    # filterpicker 1.1.0's uncertainty floor, 2^k samples / 20 in band k (`limT`), twice seis's T_k/40
    # (seis-pick PORTING.md, difference 4).
    floor = (both.uncertainty_b - 2.0 ** both.band_b / both.rate_b / 20).abs() < 1e-12
    return dict(**{a: len(x), b: len(y)}, same_sample=len(both),
                same_band=int((~bands).sum()),
                other_band={f"{i} and {j}": int(n) for (i, j), n in
                            both[bands].groupby(["band_a", "band_b"]).size().items()},
                same_uncertainty=int((~other).sum()),
                other_uncertainty_same_band=int((other & ~bands).sum()),
                other_uncertainty_same_band_at_floor_b=int((other & ~bands & floor).sum()),
                other_uncertainty_other_band=int((other & bands).sum()),
                uncertainty_relative=float(uncertainty.max()) if len(both) else 0.0)


def picks_table(table, source):
    """The picks of `source` as the pick table `octo.associate` takes (P picks of the verticals)."""
    t = table[table.source == source]
    return t[["network", "station", "location", "channel", "time", "uncertainty"]].assign(
        phase_hint="P").sort_values("time", kind="stable").reset_index(drop=True)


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


def trial_moves(catalog, workdir, event):
    """How far the trial hyp2000 read for `event` (a row of `catalog`) is from the catalog's origin, which
    seis starts from, and its model depth. The header's fields (`hyphs.for`, F4.2 for the seconds and
    the minutes of latitude and longitude, F5.2 for the depth in km) hold at most two decimals of seconds
    and minutes of 1 or more and of a depth of 10 km or more; of smaller values they could hold three,
    and two is the choice of seis's reference wrapper."""
    read, origin = file_inputs(workdir), catalog[event].preferred_origin()
    return dict(event_id=str(catalog[event].resource_id), model_depth_km=float(read["trial_model_depth"][event]) / 1000,
                time=abs(float(read["trial_origin_time"][event]) - origin.time.timestamp),
                latitude_minutes=abs(float(read["trial_latitude"][event]) - origin.latitude) * 60,
                longitude_minutes=abs(float(read["trial_longitude"][event]) - origin.longitude) * 60)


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


def stop_iterations(workdir):
    """The iteration hyp2000 stopped at for each event, from its print file (ITR, under the NSTA NPHS
    heading), in the order of the events."""
    lines = (Path(workdir) / "seis.prt").read_text().splitlines()
    return [int(lines[i + 1].split()[5]) for i, line in enumerate(lines) if line.startswith(" NSTA NPHS")]


def archive_model_depths(workdir):
    """hyp2000's model depths (km below the model top) from its archive, in the order of the events."""
    return [x.depth_km for x in ref_formats.read_archive(Path(workdir) / "seis.arc")]


def crh_three_decimals(path, velocity_model, wave="P"):
    """A CRH file as seis's reference wrapper writes it since seis#57 (31a10004): velocities and layer
    tops with three decimals where the five columns hold them, two otherwise (`crh_number` there).
    The pinned wrapper writes two. `hycrh.for` reads an explicit decimal point in F5.2."""
    WRITE_CRH(path, velocity_model, wave)
    m = ref_formats.km_model(velocity_model)
    tops = m["depth"].values - m["depth"].values[0]

    def number(value):
        return next(t for t in (f"{value:5.3f}", f"{value:5.2f}") if len(t) == 5)

    head = Path(path).read_text().splitlines()[0]
    layers = [number(v) + number(z) for v, z in zip(m["vp" if wave.upper() == "P" else "vs"].values, tops, strict=True)]
    Path(path).write_text("\n".join([head, *layers]) + "\n")


WRITE_CRH = ref_formats.write_crh


def hypoinverse_three_decimals(catalog, inventory, model, **settings):
    """`hypoinverse` with the CRH files of `crh_three_decimals`."""
    with mock.patch.object(ref_core, "write_crh", crh_three_decimals):
        return hypoinverse(catalog, inventory, model, **settings)


def stopped_at(read, stop, **settings):
    """seis on the arrays `read` of one event (`file_inputs`), ended at iteration `stop`: only the two
    thresholds of the stop test change (the RMS change, `min_rms_change`, or the step,
    `min_adjustment`, below which it stops), on which the iterations before the stop do not depend.
    None where no threshold tried ends it there."""
    for change, step in [*((c, 1e-6) for c in np.geomspace(1e-8, 1.0, 161)), *((1e-12, s) for s in np.geomspace(1e-2, 1e5, 141))]:
        out = hypo_core.locate_arrays(**read, min_rms_change=float(change), min_adjustment=float(step), **settings)
        if out["iterations"][0] == stop:
            return out
    return None


def apart(ours, theirs):
    """How far seis's origin (`locate_arrays`, one event) is from hyp2000's (its archive's event): m, s."""
    return dict(horizontal=gps2dist_azimuth(ours["latitude"][0], ours["longitude"][0], theirs.latitude, theirs.longitude)[0],
                depth=abs(float(ours["depth"][0]) - theirs.depth * 1000),
                time=abs(float(ours["origin_time"][0]) - theirs.time.timestamp),
                rms=abs(float(ours["rms"][0]) - theirs.rms))


ORIGIN = ("horizontal", "depth", "time", "rms")  # an origin's quantities in HYPO_TOLERANCE


def one_event(workdir):
    """hyp2000's origin and stop iteration in `workdir` (one event), and seis's two modes on the same
    files, each against it (`apart`). Legacy mode also ended at hyp2000's iteration (`stopped_at`): that
    shows how far apart the two are at the same iteration, not why they stop at different ones."""
    (theirs,) = ref_formats.read_archive(Path(workdir) / "seis.arc")
    (stop,) = stop_iterations(workdir)
    read = file_inputs(workdir)
    row = dict(oracle_iterations=stop, oracle_rms=theirs.rms, oracle_model_depth=theirs.depth_km * 1000)
    for mode in ("default", "legacy"):
        ours = hypo_core.locate_arrays(**read, legacy_hypoinverse141=mode == "legacy")
        row |= {f"{mode}_iterations": int(ours["iterations"][0]), f"{mode}_rms": float(ours["rms"][0]),
                f"{mode}_model_depth": float(ours["model_depth"][0]),
                **{f"{mode}_{k}_apart": v for k, v in apart(ours, theirs).items()}}
    there = stopped_at(read, stop, legacy_hypoinverse141=True)
    at_stop = dict.fromkeys(ORIGIN, np.nan) if there is None else apart(there, theirs)
    return row | {f"legacy_{k}_apart_at_oracle_stop": v for k, v in at_stop.items()}


def header_trials(workdir, event):
    """`one_event` from the 81 header trials within one unit of the one hyp2000 read for `event` (a row
    of the catalog) in `workdir`: origin time 0.01 s, latitude and longitude 0.01 minute, depth
    0.01 km, each -1, 0 and 1. A row per trial."""
    workdir = Path(workdir)
    blocks, block = [], []
    for line in (workdir / "seis.phs").read_text().splitlines():
        block.append(line)
        if line.startswith("    "):  # the terminator
            blocks.append(block)
            block = []
    head, *rest = blocks[event]
    fields = dict(d_time=(12, 16), d_latitude=(19, 23), d_longitude=(27, 31), d_depth=(31, 36))  # the header's columns
    rows = []
    for step in itertools.product((-1, 0, 1), repeat=4):
        moved = head
        for (a, b), n in zip(fields.values(), step, strict=True):
            value = int(moved[a:b]) + n
            assert 0 <= value < (6000 if b - a == 4 else 99999), "the unit stays inside its field"
            moved = f"{moved[:a]}{value:{b - a}d}{moved[b:]}"
        with tempfile.TemporaryDirectory() as wd:
            for name in ("seis.sta", "seis_p.crh", "seis_s.crh", "seis.hyp"):
                shutil.copy(workdir / name, wd)
            (Path(wd) / "seis.phs").write_text("\n".join([moved, *rest]) + "\n")
            run_program("hyp2000", cwd=wd, stdin="@seis.hyp\nLOC\nSTO\n")
            rows.append(dict(zip(fields, step, strict=True)) | one_event(wd))
    return pd.DataFrame(rows)


def summarize_trials(trials):
    """`header_trials` in summary: at how many of the trials each program stops at which iteration and
    RMS, over what depths, and at how many each mode's origin is within the oracle test's tolerances of
    hyp2000's. Both read the same files, so a trial where legacy mode, which reverts the documented
    deviations, is beyond them is not explained. `legacy_ended_at_the_oracles_iteration` describes
    those runs with the thresholds of seis's stop test chosen to end them where hyp2000 did: it does not
    say why they stop elsewhere by themselves, and no verdict rests on it."""
    def within(mode, suffix=""):
        return np.logical_and.reduce([(trials[f"{mode}_{k}_apart{suffix}"] <= HYPO_TOLERANCE[k]).to_numpy()
                                      for k in ORIGIN])

    def counts(values):
        return {str(k): int(n) for k, n in values.value_counts().sort_index().items()}

    ok = {mode: within(mode) for mode in ("default", "legacy")}
    out = dict(trials=len(trials))
    for mode in ok:
        same = (trials[f"{mode}_iterations"] == trials.oracle_iterations).to_numpy()
        out[mode] = dict(
            within_tolerances=int(ok[mode].sum()), same_stop_iteration=int(same.sum()),
            outside_with_another_stop=int((~ok[mode] & ~same).sum()),
            largest={k: float(trials[f"{mode}_{k}_apart"].max()) for k in ORIGIN})
    out["default_outside_where_legacy_is_within"] = int((~ok["default"] & ok["legacy"]).sum())
    there, reached = within("legacy", "_at_oracle_stop"), trials.legacy_horizontal_apart_at_oracle_stop.notna().to_numpy()
    out["legacy_ended_at_the_oracles_iteration"] = dict(
        reached=int(reached.sum()), within_tolerances=int(there.sum()),
        outside_by_itself_then_within=int((~ok["legacy"] & there).sum()),
        outside_by_itself_not_reached=int((~ok["legacy"] & ~reached).sum()),
        largest={k: float(trials[f"legacy_{k}_apart_at_oracle_stop"].max()) for k in ORIGIN})
    out["stops"] = {who: dict(iterations=counts(trials[f"{who}_iterations"]),
                              rms=counts(trials[f"{who}_rms"].map("{:.2f}".format)),
                              model_depth_km=[float(trials[f"{who}_model_depth"].min() / 1000),
                                              float(trials[f"{who}_model_depth"].max() / 1000)])
                    for who in ("oracle", "default", "legacy")}
    out["verdict"] = (
        "agrees within tolerance" if ok["default"].all() and ok["legacy"].all() else
        "differs: documented deviation (the default mode is beyond the tolerances at some trials, and legacy mode, "
        "which reverts the deviations PORTING.md lists for it, at none)" if ok["legacy"].all() else
        f"differs: not explained (legacy mode is beyond the tolerances at {int((~ok['legacy']).sum())} of the "
        f"{len(trials)}, on files both programs read, and the default mode at {int((~ok['default']).sum())})")
    return out


def files_verdict(runs, mode):
    """The verdict of a location stage in one of seis's modes ("default" or "legacy") from its runs on
    hyp2000's inputs (`runs`, keyed "<inputs>, <mode>"): that on every input as hyp2000 read it, the only
    one in which both programs have the same input; and, beside it, on which of the sets of inputs the
    mode is within the tolerances."""
    def ok(name, which):
        return not location_verdict(runs[f"{name}, {which}"], legacy=which == "legacy").startswith("differs")

    names = [k.removesuffix(f", {mode}") for k in runs if k.endswith(f", {mode}")]
    within = {name: ok(name, mode) for name in names}
    every = "every input as read"
    if within[every]:
        verdict = "agrees within tolerance (on every input as hyp2000 read it)"
    elif ok(every, "legacy"):
        verdict = ("differs: documented deviation (on every input as hyp2000 read it the default mode is beyond the "
                   "tolerances, and legacy mode, which reverts the deviations PORTING.md lists for it, is within them)")
    else:
        verdict = "differs: not explained (beyond the tolerances on every input as hyp2000 read it, legacy mode too)"
    return dict(verdict=verdict, within_tolerances_on=within)


RANK = ["identical", "agrees within tolerance", "agrees within random variation", "differs: documented deviation",
        "differs: seis defect", "differs: not explained"]


def worst_verdict(**verdicts):
    """The worst verdict of several stages, and the stages that have it."""
    rank = {stage: next(i for i, r in enumerate(RANK) if v.startswith(r)) for stage, v in verdicts.items()}
    low = max(rank.values())
    return f"{RANK[low]} ({', '.join(k for k, r in rank.items() if r == low)})"


def predictions_table(located, catalog, minimum):
    """The study's predictions.csv rows (01_delta.py and 01_bingham.py build them the same way)."""
    details = origin_table(located).set_index("event_id")
    origins = []
    for e, before in zip(located, catalog, strict=True):
        o = e.preferred_origin()
        new = o is not None and o.resource_id != before.preferred_origin_id
        sta = {(p.waveform_id.network_code, p.waveform_id.station_code) for p in e.picks}
        assert len(sta) >= minimum
        origins.append(dict(event_id=str(e.resource_id), new=new, stations=len(sta),
                            time=pd.Timestamp(o.time.datetime), lat=o.latitude, lon=o.longitude, depth=o.depth / 1000,
                            depth_error=(o.depth_errors.uncertainty or np.nan) / 1000,
                            datum=float(details.loc[str(e.resource_id), "depth_datum"]) if new else None,
                            rms=o.quality.standard_error,
                            remark=str(details.loc[str(e.resource_id), "remark"]) if new else ""))
    return pd.DataFrame(origins)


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


def compare_locations(ours, theirs):
    """`compare` of seis's oracle test (test_hypoinverse.py): the largest differences of each
    quantity over the events both located, and the arrivals compared; per event a row."""
    worst = dict.fromkeys(HYPO_TOLERANCE, 0.0)
    rows, flips, compared, off_taper = [], 0, 0, 0.0
    start, end, floor = RESIDUAL_TAPER
    for a, b in zip(ours, theirs, strict=True):
        o, r = a.preferred_origin(), b.preferred_origin()
        located = [x is not None and x.method_id is not None and x.method_id.id.endswith("hypoinverse")
                   for x in (o, r)]
        row = dict(event_id=str(a.resource_id), seis_located=located[0], oracle_located=located[1])
        if not all(located):
            rows.append(row)
            continue
        diff = dict(horizontal=gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)[0],
                    depth=abs(o.depth - r.depth), time=abs(o.time - r.time),
                    rms=abs(o.quality.standard_error - r.quality.standard_error),
                    gap=abs(o.quality.azimuthal_gap - r.quality.azimuthal_gap))
        errors = [0.0]
        for x, y in ((o.origin_uncertainty.horizontal_uncertainty, r.origin_uncertainty.horizontal_uncertainty),
                     (o.depth_errors.uncertainty, r.depth_errors.uncertainty)):
            assert (x is None) == (y is None)
            if x is not None:
                errors.append(max(abs(x - y) - 0.05 * y, 0.0))
        diff["error"] = max(errors)
        mine = {str(x.pick_id): x for x in o.arrivals}
        assert len(mine) == len(r.arrivals)
        for k in ("residual", "weight", "distance", "azimuth", "takeoff"):
            diff[k] = 0.0
        for y in r.arrivals:
            x = mine[str(y.pick_id)]
            compared += 1
            assert x.phase == y.phase
            diff["residual"] = max(diff["residual"], abs(x.time_residual - y.time_residual))
            diff["weight"] = max(diff["weight"], abs(x.time_weight - y.time_weight))
            diff["distance"] = max(diff["distance"], abs(x.distance - y.distance) * 111190.0)
            diff["azimuth"] = max(diff["azimuth"], abs((x.azimuth - y.azimuth + 180) % 360 - 180))
            dt = abs(x.takeoff_angle - y.takeoff_angle)
            straddle = (x.takeoff_angle - 90) * (y.takeoff_angle - 90) < 0
            if dt > HYPO_TOLERANCE["takeoff"] and straddle and abs(x.time_residual - y.time_residual) < 0.02:
                flips += 1
            else:
                diff["takeoff"] = max(diff["takeoff"], dt)
        for k, v in diff.items():
            assert math.isfinite(v), k
            worst[k] = max(worst[k], v)
        on_taper = any(start <= abs(x.time_residual) / max(q.quality.standard_error, floor) <= end
                       for q in (o, r) for x in q.arrivals)
        if not on_taper:
            off_taper = max(off_taper, diff["weight"])
        # the origin as hyp2000's archive prints it: 0.01 s, 0.01 minute and 0.01 km
        as_printed = (abs(o.time - r.time) <= 0.005 + 1e-6 and abs(o.depth - r.depth) <= 5 + 1e-6
                      and all(abs(x - y) * 60 <= 0.005 + 1e-9 for x, y in ((o.latitude, r.latitude),
                                                                          (o.longitude, r.longitude))))
        row.update(diff, origin_as_printed=as_printed, on_residual_taper=on_taper, seis_latitude=o.latitude, seis_longitude=o.longitude, seis_depth=o.depth,
                   seis_time=str(o.time), oracle_latitude=r.latitude, oracle_longitude=r.longitude,
                   oracle_depth=r.depth, oracle_time=str(r.time), seis_rms=o.quality.standard_error,
                   oracle_rms=r.quality.standard_error, arrivals=len(r.arrivals))
        rows.append(row)
    within = {k: bool(worst[k] <= HYPO_TOLERANCE[k]) for k in HYPO_TOLERANCE}
    return pd.DataFrame(rows), dict(worst=worst, tolerance=HYPO_TOLERANCE, within=within, flips=flips,
                                    weight_off_taper=off_taper,
                                    origins_as_printed=sum(x.get("origin_as_printed", False) for x in rows),
                                    arrivals=compared)
