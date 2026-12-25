# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The originals of the chain records -> picks -> events -> locations, each on seis's own input
of its stage, as seis's oracle tests run them:

- `obspy_velocity`, `obspy_bandpass`: ObsPy 1.5.2's detrend, taper, remove_response and bandpass;
- `filterpicker`: filterpicker 1.1.0, M. Bagagli's NumPy reimplementation of FilterPicker (Lomax
  et al., 2012; not Lomax's own program), through `seis.test.reference.pick.filterpicker110`;
- `Associators`: PyOcto 0.2.2 and seis's `octo.compat`, which has PyOcto's interface, on the same
  picks, stations, files of travel times and settings;
- `double_precision`: an experiment, not an oracle: Hypoinverse with every real in double precision
  (scripts/39_build_hyp2000_double.sh), to see which differences its single precision makes;
- `ref_hypo.locate`: Hypoinverse 1.41 (hyp2000) on the same catalog, with `compare_locations` and the
  limits of seis's oracle test. Hypoinverse reads rounded files: `as_read` gives seis any of its
  inputs as they stand there. It puts the top of the model at the stations, and seis at the depths
  given, below sea level: `below_stations` is seis with the model where Hypoinverse has it.

Catalogs are seis's event tables throughout.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock
import itertools
import os

import numpy as np
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from seis import core, pick
import seis.associate.octo as octo
import seis.associate.octo.compat as compat
import seis.associate.octo.core as octo_core
import seis.io as sio
import seis.locate.hypoinverse as hypo
import seis.test.reference.hypoinverse as ref_hypo
import seis.test.reference.pick as ref_pick
import seis.test.reference.pyocto as ref_pyocto

NSLC = ["network", "station", "location", "channel"]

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


DOUBLE = Path(__file__).resolve().parents[1] / "build" / "hyp2000-double"


def double_precision(catalog, stations, model):
    """`ref_hypo.locate` with the build of hyp2000 in double precision."""
    with mock.patch.dict(os.environ, SEIS_BIN_DIR=str(DOUBLE)):
        return ref_hypo.locate(catalog, stations, model)


def predictions_table(located):
    """The rows of the study's predictions.csv, as its first script builds them."""
    o = hypo.origin_table(located).query("preferred")
    picks = located.picks
    stations = (picks.network + "." + picks.station).groupby(picks.event_id).nunique()
    return pd.DataFrame(dict(
        event_id=o.event_id, new=o.depth_datum.notna(), stations=o.event_id.map(stations), time=o.time,
        lat=o.latitude, lon=o.longitude, depth=o.depth / 1000, depth_error=o.depth_uncertainty / 1000,
        datum=o.depth_datum, rms=o.standard_error, remark=o.remark.fillna("")))


# What the study itself has, and why no verdict rests on it.
STUDY_PLACES = "the study's own locations, layers from sea level, against hyp2000's, layers from the stations: not the same input"
STUDY_EVENTS = ("the study's own association, on travel times of its own 1 km apart, against PyOcto's, on the shared files: "
                "not the same input, so no verdict; the stage's verdict is that of octo.compat on the same files")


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


def obspy_bandpass(stream, **band) -> obspy.Stream:
    """ObsPy's `filter("bandpass", ...)` of the traces of `stream`, on a copy."""
    st = stream.copy()
    st.filter("bandpass", **band)
    return st


def filterpicker(stream):
    """seis's FilterPicker (default and legacy) and filterpicker 1.1.0 with the same settings on every
    trace of `stream`, an ObsPy stream: a row for each pick and source, with its time, uncertainty and
    the period of the band that triggered."""
    codes = [*NSLC, "time", "uncertainty", "period"]
    tables = [pick.filterpicker(stream)[codes].assign(source="seis"),
              pick.legacy.filterpicker(stream)[codes].assign(source="seis_legacy")]
    for tr in stream:
        theirs, _ = ref_pick.filterpicker110(tr.data, tr.stats.sampling_rate)
        offset = pd.to_timedelta(np.round(theirs["index"] * (1e9 / tr.stats.sampling_rate)), unit="ns")
        tables.append(pd.DataFrame(dict(
            network=tr.stats.network, station=tr.stats.station, location=tr.stats.location, channel=tr.stats.channel,
            time=pd.Timestamp(tr.stats.starttime.ns) + offset, uncertainty=theirs["uncertainty"],
            period=2.0 ** theirs["band"] / tr.stats.sampling_rate, source="filterpicker110")))
    return pd.concat([x for x in tables if len(x)], ignore_index=True)


def compare_picks(table, a, b):
    """Picks of sources `a` and `b`, paired by channel and time (the same sample)."""
    x, y = (table[table.source == s].set_index([*NSLC, "time"]) for s in (a, b))
    both = x.merge(y, left_index=True, right_index=True, suffixes=("_a", "_b"), validate="1:1")
    uncertainty = (both.uncertainty_a - both.uncertainty_b).abs() / both.uncertainty_b
    bands = both.period_a != both.period_b
    other = both.uncertainty_a != both.uncertainty_b
    # filterpicker 1.1.0's uncertainty floor, a 20th of the band's period, twice seis's
    # (seis-pick PORTING.md, difference 4).
    floor = (both.uncertainty_b - both.period_b / 20).abs() < 1e-12
    return dict(**{a: len(x), b: len(y)}, same_sample=len(both), same_band=int((~bands).sum()),
                same_uncertainty=int((~other).sum()),
                other_uncertainty_same_band=int((other & ~bands).sum()),
                other_uncertainty_same_band_at_floor_b=int((other & ~bands & floor).sum()),
                other_uncertainty_other_band=int((other & bands).sum()),
                uncertainty_relative=float(uncertainty.max()) if len(both) else 0.0)


def picks_table(table, source):
    """The picks of `source` as a pick table for an associator (P picks of the verticals)."""
    return table[table.source == source].assign(phase_hint="P").sort_values("time", kind="stable").reset_index(drop=True)


class Associators:
    """PyOcto 0.2.2 and seis's `octo.compat` on the same input: `picks`, their stations in seis's
    projection, a file of travel times in the layers of `model` for each station (or one for all, moved to
    sea level, where the search starts there), and the search volume and minima given to
    `octo.associate`. seis's eikonal solver computes the files, so this compares the searches."""

    MARGIN = 20.0  # km around the stations, the default of `octo.associate`
    # Between the nodes of the files (km): PyOcto moves each interface up to a node, and with seis's 1 km
    # between them its times would be 0.1-0.3 s short.
    DELTA = 0.1

    def __init__(self, picks, inventory, model, workdir, *, depth_min, depth_max, min_picks, min_p_picks):
        self.picks = picks.reset_index(drop=True)
        self.start = self.picks.time.min()
        self.table = pd.DataFrame(dict(station=self.picks.network + "." + self.picks.station, phase=self.picks.phase_hint,
                                       time=(self.picks.time - self.start).dt.total_seconds()))
        channels = self.picks[NSLC].drop_duplicates(["network", "station"]).merge(
            core.channel_table(inventory).drop_duplicates(NSLC), on=NSLC, validate="1:1")
        channels = channels.assign(id=channels.network + "." + channels.station, elevation=channels.elevation - channels.depth)
        self.crs = compat.get_crs(channels)
        x, y = self.crs.to_xy(channels.latitude, channels.longitude)
        self.stations = channels[["id", "elevation"]].assign(x=x, y=y, z=-channels.elevation / 1000)
        limits = {k: (v.min() - self.MARGIN, v.max() + self.MARGIN) for k, v in (("xlim", x), ("ylim", y))}
        top, bottom = depth_min / 1000, depth_max / 1000
        reach = float(np.hypot(*(b - a for a, b in limits.values())))
        # PyOcto takes velocities as linear between the rows: two rows at each interface make it a step.
        rows = model.to_frame() / 1000
        steps = pd.DataFrame({k: np.repeat(rows[c].to_numpy(), 2)[i:len(rows) * 2 - 1 + i]
                              for k, c, i in (("depth", "depth_min", 1), ("vp", "vp", 0), ("vs", "vs", 0))})
        below = bottom + 2 * self.MARGIN - self.stations.z.min()
        Path(workdir).mkdir(exist_ok=True)
        if top < self.stations.z.max():
            self.kind, self.surface = "StationSpecificVelocityModel1D", {}
            self.path = Path(workdir) / "station-tables"
            compat.StationSpecificVelocityModel1D.create_model(
                steps, self.DELTA, reach, below, self.stations.z.max() - top + 1.0, self.stations, self.path)
        else:
            self.kind = "VelocityModel1D"
            surface = model.at(depth=0.0)
            self.surface = {f"surface_{w}_velocity": float(surface[f"v{w}"]) / 1000 for w in "ps"}
            self.path = Path(workdir) / "table"
            compat.VelocityModel1D.create_model(steps, self.DELTA, reach, below, self.path)
        self.settings = dict(limits, zlim=(top, bottom),
                             time_before=self._time_before(inventory, model, depth_min=depth_min, depth_max=depth_max,
                                                           min_picks=min_picks, min_p_picks=min_p_picks),
                             n_picks=min_picks, n_p_picks=min_p_picks, n_s_picks=0, n_p_and_s_picks=0)

    def _time_before(self, *args, **settings):
        """How far back `octo.associate` lets each slice of time reach (s) on the same input: it finds that
        itself, from the longest travel time, and does not return it."""
        found, original = [], octo_core._time_before

        def spy(*a):
            found.append(original(*a))
            return found[-1]

        with mock.patch.object(octo_core, "_time_before", spy):
            octo.associate(self.picks, *args, **settings)
        return found[0] + octo.SETTINGS["tolerance"]

    def _run(self, module, **mode):
        tables = getattr(module, self.kind)(self.path, 2.0, **self.surface)
        return module.OctoAssociator(velocity_model=tables, **self.settings, **mode).associate(self.table, self.stations)

    def pyocto(self):
        return self._run(ref_pyocto.load(), n_threads=1)

    def seis(self, legacy=False):
        return self._run(compat, legacy_pyocto=legacy)

    def catalog(self, result):
        """Event tables of `(events, assignments)`."""
        events, assignments = result
        ids = "pyocto/" + events.idx.astype(str)
        latitude, longitude = self.crs.to_latlon(events.x, events.y)
        origins = pd.DataFrame(dict(event_id=ids, time=self.start + pd.to_timedelta(events.time, unit="s"),
                                    latitude=latitude, longitude=longitude, depth=events.z * 1000, preferred=True))
        picks = self.picks.iloc[assignments.pick_idx].reset_index(drop=True)
        return core.to_tables(dict(events=origins[["event_id"]], origins=origins, picks=picks.assign(
            event_id="pyocto/" + assignments.event_idx.astype(str))))


def compare_octo(ours, theirs):
    """Events with the same picks, paired, and the largest differences of time (s), place (m) and residual (s)."""
    def by_picks(result):
        events, assignments = result
        groups = assignments.sort_values("pick_idx").groupby("event_idx")
        return events.set_index("idx").assign(key=groups.pick_idx.agg(tuple), residual=groups.residual.agg(tuple))

    a, b = by_picks(ours), by_picks(theirs)
    both = a.merge(b, on="key", suffixes=("_a", "_b"))
    out = dict(seis_events=len(a), oracle_events=len(b), same_picks=len(both),
               seis_assignments=len(ours[1]), oracle_assignments=len(theirs[1]))
    if len(both):
        d = {k: (both[f"{k}_a"] - both[f"{k}_b"]).abs() for k in ("time", "x", "y", "z")}
        out.update(time=float(d["time"].max()), horizontal=float(np.hypot(d["x"], d["y"]).max() * 1000),
                   depth=float(d["z"].max() * 1000), identical=int((sum(d.values()) == 0).sum()),
                   residual=float(max(np.abs(np.subtract(x, y)).max() for x, y in zip(both.residual_a, both.residual_b))))
    return out


def by_station_and_time(catalog):
    """The event ids of a catalog by their picks, sorted (station, time) pairs."""
    return {tuple(sorted(zip(g.network + "." + g.station, g.time.astype(str)))): event
            for event, g in catalog.picks.groupby("event_id")}


def compare_events(ours, theirs):
    """Two associated catalogs: the events with the same picks, and how far apart their origins are at most."""
    a, b = by_station_and_time(ours), by_station_and_time(theirs)
    x, y = (c.origins.query("preferred").set_index("event_id") for c in (ours, theirs))
    pairs = [(x.loc[a[k]], y.loc[b[k]]) for k in a.keys() & b.keys()]
    return dict(seis_events=len(a), oracle_events=len(b), same_picks=len(pairs),
                time=max((abs((o.time - r.time).total_seconds()) for o, r in pairs), default=None),
                horizontal=max((metres(o, r) for o, r in pairs), default=None),
                depth=max((abs(o.depth - r.depth) for o, r in pairs), default=None))


def metres(a, b):
    """The distance between two epicentres."""
    return gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0]


# The inputs that hyp2000 reads from the files of seis's reference wrapper: the pick times from the phase
# cards (0.01 s), the trial hypocentres from the archive headers (0.01 s, 0.01 minute, 0.01 km), the
# station coordinates (0.0001 minute, whole metres) and the CRH models (0.001 km/s).
FILE_INPUTS = ("times", "trial", "stations", "model")


def as_read(catalog, stations, model, workdir, inputs=FILE_INPUTS):
    """The arguments of a location with those of `inputs` as hyp2000 read them in `workdir`."""
    workdir = Path(workdir)
    read = hypo.io.read_inputs(workdir / "seis.sta", workdir / "seis.phs")
    # Its events have numbers: 1 is the first of the catalog.
    number = dict(zip(catalog.events.event_id, (np.arange(len(catalog.events)) + 1).astype(str)))
    if "times" in inputs:
        key = ["event_id", *NSLC, "phase_hint"]
        picks = catalog.picks
        times = picks[key].assign(event_id=picks.event_id.map(number)).merge(
            read["catalog"].picks[[*key, "time"]], how="left", validate="1:1").time
        assert (times.to_numpy() - picks.time).abs().max() <= pd.Timedelta("5.001ms")
        catalog = catalog.replace(picks=picks.assign(time=times.to_numpy()))
    if "trial" in inputs:
        trial = ["time", "latitude", "longitude", "depth"]
        rows = read["catalog"].origins.set_index("event_id").loc[catalog.origins.event_id.map(number), trial]
        catalog = catalog.replace(origins=catalog.origins.assign(**{k: rows[k].to_numpy() for k in trial}))
    if "stations" in inputs:
        stations = read["stations"]
    if "model" in inputs:
        model = sio.read_velocity_model(workdir / "seis_p.crh", s_source=workdir / "seis_s.crh")
    return catalog, stations, model


def below_stations(catalog, stations, model):
    """`hypo.locate` with the top of `model` at the height of the stations closest to each event's start,
    where Hypoinverse and `hypo.legacy.locate` put it; `hypo.locate` takes its depths as below sea level."""
    found = hypo.origin_table(hypo.locate(catalog, stations, model).catalog)
    assert set(found.event_id) == set(catalog.events.event_id), "every event located"
    layers = model.to_frame()
    depth = layers.depth_min - layers.depth_min.iloc[0]
    return core.concat_tables([
        hypo.locate(catalog.select(rows.event_id), stations, layers.assign(depth_min=depth - datum)).catalog
        for datum, rows in found.groupby("depth_datum")])


MODES = dict(default=below_stations, legacy=lambda *args: hypo.legacy.locate(*args).catalog)


DOUBLED = "every input as read, legacy, against hyp2000 in double precision"


def on_files(catalog, stations, model, theirs, workdir, runs):
    """Both modes of seis with hyp2000's inputs in `workdir` against its locations `theirs`: for each of
    `runs` (name: the inputs as read) the summary, keyed "<name>, <mode>", and the rows of the events; and
    legacy mode on every input as read against hyp2000 in double precision (`DOUBLED`)."""
    out, rows = {}, []
    for name, inputs in runs.items():
        given = as_read(catalog, stations, model, workdir, inputs)
        for mode, locate in MODES.items():
            table, out[f"{name}, {mode}"] = compare_locations(locate(*given), theirs)
            rows.append(table.assign(mode=f"{mode}, {name}"))
    given = as_read(catalog, stations, model, workdir)
    table, out[DOUBLED] = compare_locations(MODES["legacy"](*given), double_precision(catalog, stations, model))
    rows.append(table.assign(mode="legacy, every input as read, against hyp2000 in double precision"))
    return out, pd.concat(rows, ignore_index=True)


def on_moved_picks(catalog, stations, model, theirs, seed, draws=100):
    """Both modes on `draws` sets of pick times that all write the same phase cards (`catalog` at the cards'
    times plus a uniform offset of at most 0.005 s), against hyp2000's locations: the rows of the events."""
    rng, rows, picks = np.random.default_rng(seed), [], catalog.picks
    for k in range(draws):
        offset = pd.to_timedelta(rng.uniform(-0.005, 0.005, len(picks)), unit="s")
        moved = catalog.replace(picks=picks.assign(time=picks.time + offset))
        rows += [compare_locations(locate(moved, stations, model), theirs)[0].assign(mode=mode, draw=k)
                 for mode, locate in MODES.items()]
    return pd.concat(rows, ignore_index=True)


ORIGIN = ("horizontal", "depth", "time", "rms")  # an origin's quantities in HYPO_TOLERANCE


def header_trials(workdir, event, trials_dir):
    """hyp2000 and both modes of seis from the 81 header trials within one unit of the one that hyp2000 read
    in `workdir` for `event` (a row of the catalog): origin time 0.01 s, latitude and longitude
    0.01 minute, depth 0.01 km, each -1, 0 and 1, and legacy mode against hyp2000 in double precision from
    the same. A row for each trial. The files go to `trials_dir`."""
    read = hypo.io.read_inputs(Path(workdir) / "seis.sta", Path(workdir) / "seis.phs")
    model = sio.read_velocity_model(Path(workdir) / "seis_p.crh", s_source=Path(workdir) / "seis_s.crh")
    one = read["catalog"].select(str(event + 1))
    origin, picks = one.origins.iloc[0], one.picks.drop(columns="resource_id")
    steps = pd.DataFrame(itertools.product((-1, 0, 1), repeat=4), columns=["d_time", "d_latitude", "d_longitude", "d_depth"])
    ids = (steps.index + 1).astype(str)
    origins = pd.DataFrame(dict(
        event_id=ids, preferred=True, time=origin.time + pd.to_timedelta(steps.d_time * 10, unit="ms"),
        latitude=origin.latitude + steps.d_latitude * 0.01 / 60, longitude=origin.longitude + steps.d_longitude * 0.01 / 60,
        depth=origin.depth + steps.d_depth * 10.0))
    trials = core.to_tables(dict(events=origins[["event_id"]], origins=origins,
                                 picks=pd.concat([picks.assign(event_id=i) for i in ids], ignore_index=True)))
    Path(trials_dir).mkdir()
    theirs = ref_hypo.locate(trials, read["stations"], model, workdir=trials_dir)
    given = as_read(trials, read["stations"], model, trials_dir)
    assert given[0].origins[["time", "latitude", "longitude", "depth"]].drop_duplicates().shape[0] == len(steps)
    out = steps.assign(oracle_rms=hypo.origin_table(theirs).standard_error, oracle_model_depth=hypo.origin_table(theirs).model_depth)
    for mode, locate in MODES.items():
        found = locate(*given)
        apart = compare_locations(found, theirs)[0].set_index("event_id").loc[ids]
        table = hypo.origin_table(found).set_index("event_id").loc[ids]
        out[f"{mode}_rms"], out[f"{mode}_model_depth"] = table.standard_error.to_numpy(), table.model_depth.to_numpy()
        for k in ORIGIN:
            out[f"{mode}_{k}_apart"] = apart[k].to_numpy()
    doubled = double_precision(trials, read["stations"], model)
    apart = compare_locations(found, doubled)[0].set_index("event_id").loc[ids]  # `found`: legacy mode's
    for k in ORIGIN:
        out[f"legacy_{k}_apart_from_double"] = apart[k].to_numpy()
    return out


SINGLE = ("of hyp2000 in double precision with more precise angle constants legacy mode is within them everywhere: "
          "seis-hypoinverse PORTING.md, Single precision in the original")


def summarize_trials(trials):
    """`header_trials` in summary: at how many of the trials each mode's origin is within the oracle test's
    tolerances of hyp2000's, and the RMS and depths each program ends with. Both read the same files, so
    a trial where legacy mode, which reverts the documented deviations, is beyond them is explained only if
    it is within them of hyp2000 in double precision."""
    ok = {mode: np.logical_and.reduce([trials[f"{mode}_{k}_apart"] <= HYPO_TOLERANCE[k] for k in ORIGIN]) for mode in MODES}
    out = dict(trials=len(trials))
    for mode in MODES:
        out[mode] = dict(within_tolerances=int(ok[mode].sum()),
                         largest={k: float(trials[f"{mode}_{k}_apart"].max()) for k in ORIGIN})
    out["default_outside_where_legacy_is_within"] = int((~ok["default"] & ok["legacy"]).sum())
    exact = np.logical_and.reduce([trials[f"legacy_{k}_apart_from_double"] <= HYPO_TOLERANCE[k] for k in ORIGIN])
    out["legacy_against_double_precision"] = dict(
        within_tolerances=int(exact.sum()), largest={k: float(trials[f"legacy_{k}_apart_from_double"].max()) for k in ORIGIN})
    out["ends"] = {who: dict(rms={str(k): int(n) for k, n in
                                  trials[f"{who}_rms"].map("{:.2f}".format).value_counts().sort_index().items()},
                             model_depth_km=[float(trials[f"{who}_model_depth"].min() / 1000),
                                             float(trials[f"{who}_model_depth"].max() / 1000)])
                   for who in ("oracle", *MODES)}
    out["verdict"] = (
        "agrees within tolerance" if ok["default"].all() and ok["legacy"].all() else
        "differs: documented deviation (the default mode is beyond the tolerances at some trials, and legacy mode, "
        "which reverts the deviations PORTING.md lists for it, at none)" if ok["legacy"].all() else
        f"differs: documented deviation (legacy mode is beyond the tolerances at {int((~ok['legacy']).sum())} of the "
        f"{len(trials)} and the default mode at {int((~ok['default']).sum())}; {SINGLE})" if exact.all() else
        f"differs: not explained (legacy mode is beyond the tolerances at {int((~ok['legacy']).sum())} of the "
        f"{len(trials)}, on files both programs read, and the default mode at {int((~ok['default']).sum())})")
    return out


def files_verdict(runs, mode):
    """The verdict of a location stage in one of seis's modes ("default" or "legacy") from its runs on
    hyp2000's inputs (`runs`, keyed "<inputs>, <mode>"): that on every input as hyp2000 read it, the only
    one in which both programs have the same input; and, beside it, on which of the sets of inputs the
    mode is within the tolerances. In all of them the layers begin at the stations, as in hyp2000."""
    def ok(name, which):
        return not location_verdict(runs[f"{name}, {which}"], legacy=which == "legacy").startswith("differs")

    names = [k.removesuffix(f", {mode}") for k in runs if k.endswith(f", {mode}")]
    within = {name: ok(name, mode) for name in names}
    every = "every input as read"
    if within[every]:
        verdict = "agrees within tolerance (on every input as hyp2000 read it, layers from the stations)"
    elif ok(every, "legacy"):
        verdict = ("differs: documented deviation (on every input as hyp2000 read it, layers from the stations, the default mode is beyond the "
                   "tolerances, and legacy mode, which reverts the deviations PORTING.md lists for it, is within them)")
    elif not location_verdict(runs[DOUBLED], legacy=True).startswith("differs"):
        verdict = ("differs: documented deviation (beyond the tolerances on every input as hyp2000 read it, legacy mode "
                   f"too; {SINGLE})")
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


def arrivals_table(ours, theirs):
    """Per arrival of the events both programs located: residuals, weights and the event's RMS of
    each, and the residual in RMS units (where a reading sits on Hypoinverse's residual taper)."""
    (o, x), (r, y) = _located(ours), _located(theirs)
    both = x.merge(y, on=["event_id", "pick_id"], suffixes=("", "_oracle"), validate="1:1")
    station = ours.picks.set_index("resource_id").station
    seis_rms, oracle_rms = (both.event_id.map(t.standard_error) for t in (o, r))
    # Not the pick's id: seis makes a new random one on every run.
    return pd.DataFrame(dict(
        event_id=both.event_id, station=both.pick_id.map(station), phase=both.phase,
        seis_residual=both.time_residual, oracle_residual=both.time_residual_oracle,
        seis_weight=both.time_weight, oracle_weight=both.time_weight_oracle,
        weight_difference=(both.time_weight - both.time_weight_oracle).abs(),
        seis_rms=seis_rms, oracle_rms=oracle_rms, seis_residual_in_rms=both.time_residual.abs() / seis_rms))


def _located(catalog):
    """The preferred Hypoinverse origins of a catalog by event, and their arrivals."""
    origins = hypo.origin_table(catalog).query("preferred").set_index("event_id")
    return origins, catalog.arrivals[catalog.arrivals.origin_id.isin(origins.resource_id)]


def compare_locations(ours, theirs):
    """`compare` of seis's oracle test (test_hypoinverse.py): the largest differences of each
    quantity over the events both located, and the arrivals compared; per event a row."""
    (origins, arrivals), (their_origins, their_arrivals) = _located(ours), _located(theirs)
    worst = dict.fromkeys(HYPO_TOLERANCE, 0.0)
    rows, flips, compared, off_taper = [], 0, 0, 0.0
    start, end, floor = RESIDUAL_TAPER
    for event in theirs.events.event_id:
        row = dict(event_id=event, seis_located=event in origins.index, oracle_located=event in their_origins.index)
        rows.append(row)
        if not (row["seis_located"] and row["oracle_located"]):
            continue
        o, r = origins.loc[event], their_origins.loc[event]
        x, y = (a[a.event_id == event] for a in (arrivals, their_arrivals))
        both = x.merge(y, on=["pick_id", "phase"], suffixes=("", "_r"), validate="1:1")
        assert len(both) == len(x) == len(y)
        compared += len(both)
        errors = pd.DataFrame([[t.horizontal_uncertainty, t.depth_uncertainty] for t in (o, r)], index=["o", "r"])
        assert (errors.loc["o"].isna() == errors.loc["r"].isna()).all()
        apart = lambda k: (both[k] - both[f"{k}_r"]).abs()  # noqa: E731
        takeoff, residual = apart("takeoff_angle"), apart("time_residual")
        flip = ((takeoff > HYPO_TOLERANCE["takeoff"]) & (residual < 0.02)
                & ((both.takeoff_angle - 90) * (both.takeoff_angle_r - 90) < 0))
        flips += int(flip.sum())
        diff = dict(horizontal=metres(o, r), depth=abs(o.depth - r.depth), time=abs((o.time - r.time).total_seconds()),
                    rms=abs(o.standard_error - r.standard_error), gap=abs(o.azimuthal_gap - r.azimuthal_gap),
                    error=max(((errors.loc["o"] - errors.loc["r"]).abs() - 0.05 * errors.loc["r"]).max(), 0.0),
                    residual=residual.max(), weight=apart("time_weight").max(), distance=apart("distance").max() * 111190.0,
                    azimuth=((both.azimuth - both.azimuth_r + 180) % 360 - 180).abs().max(),
                    takeoff=takeoff[~flip].max() if (~flip).any() else 0.0)
        assert np.isfinite(list(diff.values())).all(), diff
        for k, v in diff.items():
            worst[k] = max(worst[k], float(v))
        on_taper = any((a.time_residual.abs() / max(q.standard_error, floor)).between(start, end).any()
                       for q, a in ((o, x), (r, y)))
        if not on_taper:
            off_taper = max(off_taper, float(diff["weight"]))
        # the origin as hyp2000's archive prints it: 0.01 s, 0.01 minute and 0.01 km
        as_printed = (diff["time"] <= 0.005 + 1e-6 and diff["depth"] <= 5 + 1e-6
                      and all(abs(o[k] - r[k]) * 60 <= 0.005 + 1e-9 for k in ("latitude", "longitude")))
        row.update(diff, origin_as_printed=as_printed, on_residual_taper=on_taper, arrivals=len(both),
                   **{f"{who}_{name}": q[k] for who, q in (("seis", o), ("oracle", r)) for name, k in (
                       ("latitude", "latitude"), ("longitude", "longitude"), ("depth", "depth"), ("time", "time"),
                       ("rms", "standard_error"))})
    within = {k: bool(worst[k] <= HYPO_TOLERANCE[k]) for k in HYPO_TOLERANCE}
    return pd.DataFrame(rows), dict(worst=worst, tolerance=HYPO_TOLERANCE, within=within, flips=flips,
                                    weight_off_taper=off_taper,
                                    origins_as_printed=sum(bool(x.get("origin_as_printed", False)) for x in rows),
                                    arrivals=compared)
