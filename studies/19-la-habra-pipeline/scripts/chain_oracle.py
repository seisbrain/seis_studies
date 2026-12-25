# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The originals of the chain picks -> events -> locations, each on seis's own input of its stage, as
seis's oracle tests run them:

- `Associators`: PyOcto 0.2.2 and seis's `octo.compat`, which has PyOcto's interface, on the same
  picks, stations, file of travel times and settings;
- `ref_hypo.locate`: Hypoinverse 1.41 (hyp2000) on the same catalog, with `compare_locations` and the
  limits of seis's oracle test. Hypoinverse reads rounded files: `as_read` gives seis its inputs as they
  stand there. It puts the top of the model at the stations, and seis at the depths given, below sea
  level: `below_stations` is seis with the model where Hypoinverse has it.

Catalogs are seis's event tables throughout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from seis import core
import seis.associate.octo.compat as compat
import seis.io as sio
import seis.locate.hypoinverse as hypo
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
# seis's default residual weighting (Hypoinverse's RMS command): weights taper from 1.5 to 3 times
# the RMS, which is at least 0.16 s. A reading there moves every weight of its event, which are
# normalized together, so the exception holds for the events with a reading on the taper.
RESIDUAL_TAPER = (1.5, 3.0, 0.16)
# The oracle test's limits beyond HYPO_TOLERANCE: the azimuthal gap in legacy mode (whole degrees in both),
# and the share of the arrivals whose ray may change between up and down at about the same time.
LEGACY_GAP, FLIPS = 1.0, 0.02
ORIGIN = ("horizontal", "depth", "time", "rms")  # an origin's quantities in HYPO_TOLERANCE


class Associators:
    """PyOcto 0.2.2 and seis's `octo.compat` on the same input: `picks`, their stations in seis's
    projection, one file of travel times in the layers of `model`, moved to sea level, where the search
    starts, and the search volume and minima given to `octo.associate`. seis's eikonal solver computes
    the file, so this compares the searches."""

    MARGIN = 20.0  # km around the stations, the default of `octo.associate`
    # Between the nodes of the file (km): PyOcto moves each interface up to a node, and with seis's 1 km
    # between them its times would be too short.
    DELTA = 0.1
    # How far each slice of time reaches back (s): what `octo.associate` takes for these picks, stations and
    # model, the longest S travel time in the search volume and its `tolerance` (43_oracle_catalog.py checks
    # that with this value it gives the study's events).
    TIME_BEFORE = 38.428

    def __init__(self, picks, inventory, model, workdir, *, depth_max, min_picks, min_p_picks, min_s_picks):
        self.picks = picks.reset_index(drop=True)
        self.start = self.picks.time.min()
        self.table = pd.DataFrame(dict(station=self.picks.network + "." + self.picks.station, phase=self.picks.phase_hint,
                                       time=(self.picks.time - self.start).dt.total_seconds()))
        channels = core.channel_table(inventory).drop_duplicates(["network", "station"])
        channels = channels.assign(id=channels.network + "." + channels.station, elevation=channels.elevation - channels.depth)
        channels = channels[channels.id.isin(self.table.station)]
        assert set(channels.id) == set(self.table.station) and (channels.elevation >= 0).all()
        self.crs = compat.get_crs(channels)
        x, y = self.crs.to_xy(channels.latitude, channels.longitude)
        self.stations = channels[["id", "elevation"]].assign(x=x, y=y, z=-channels.elevation / 1000)
        limits = {k: (v.min() - self.MARGIN, v.max() + self.MARGIN) for k, v in (("xlim", x), ("ylim", y))}
        bottom = depth_max / 1000
        reach = float(np.hypot(*(b - a for a, b in limits.values())))
        # PyOcto takes velocities as linear between the rows: two rows at each interface make it a step.
        rows = model.to_frame() / 1000
        steps = pd.DataFrame({k: np.repeat(rows[c].to_numpy(), 2)[i:len(rows) * 2 - 1 + i]
                              for k, c, i in (("depth", "depth_min", 1), ("vp", "vp", 0), ("vs", "vs", 0))})
        surface = model.at(depth=0.0)
        self.surface = {f"surface_{w}_velocity": float(surface[f"v{w}"]) / 1000 for w in "ps"}
        self.path = Path(workdir) / "table"
        compat.VelocityModel1D.create_model(steps, self.DELTA, reach, bottom + 2 * self.MARGIN, self.path)
        self.settings = dict(limits, zlim=(0.0, bottom), time_before=self.TIME_BEFORE,
                             n_picks=min_picks, n_p_picks=min_p_picks, n_s_picks=min_s_picks, n_p_and_s_picks=0)

    def _run(self, module, **mode):
        tables = module.VelocityModel1D(self.path, 2.0, **self.surface)
        return module.OctoAssociator(velocity_model=tables, **self.settings, **mode).associate(self.table, self.stations)

    def pyocto(self):
        return self._run(ref_pyocto.load(), n_threads=1)

    def seis(self, legacy=False):
        return self._run(compat, legacy_pyocto=legacy)

    def catalog(self, result):
        """Event tables of `(events, assignments)`."""
        events, assignments = result
        latitude, longitude = self.crs.to_latlon(events.x, events.y)
        origins = pd.DataFrame(dict(event_id="pyocto/" + events.idx.astype(str),
                                    time=self.start + pd.to_timedelta(events.time, unit="s"),
                                    latitude=latitude, longitude=longitude, depth=events.z * 1000, preferred=True))
        picks = self.picks.iloc[assignments.pick_idx].reset_index(drop=True)
        return core.to_tables(dict(events=origins[["event_id"]], origins=origins, picks=picks.assign(
            event_id="pyocto/" + assignments.event_idx.astype(str))))


def compare_octo(ours, theirs, same):
    """Events with the same picks, paired, and the largest differences of time (s), place (m) and residual (s).

    `same` numbers the rows of the picks, with one number for picks of one station, phase and time
    (PASC's two sensors): which of them an event takes is chance in PyOcto (seis-octo PORTING.md,
    deviation 4).
    """
    def by_picks(result):
        events, assignments = result
        groups = assignments.assign(pick=same[assignments.pick_idx]).sort_values("pick").groupby("event_idx")
        return events.set_index("idx").assign(key=groups.pick.agg(tuple), residual=groups.residual.agg(tuple))

    a, b = by_picks(ours), by_picks(theirs)
    both = a.merge(b, on="key", suffixes=("_a", "_b"))
    out = dict(seis_events=len(a), oracle_events=len(b), same_picks=len(both),
               seis_assignments=len(ours[1]), oracle_assignments=len(theirs[1]))
    # The events without a partner: how many picks those of seis and those of PyOcto have, and share.
    alone = [{x for key in own.key[~own.key.isin(both.key)] for x in key} for own in (a, b)]
    out["events_without_partner"] = dict(
        seis=len(a) - len(both), oracle=len(b) - len(both), picks_of_both=len(alone[0] & alone[1]),
        picks_only_seis=len(alone[0] - alone[1]), picks_only_oracle=len(alone[1] - alone[0]))
    if len(both):
        d = {k: (both[f"{k}_a"] - both[f"{k}_b"]).abs() for k in ("time", "x", "y", "z")}
        out.update(time=float(d["time"].max()), horizontal=float(np.hypot(d["x"], d["y"]).max() * 1000),
                   depth=float(d["z"].max() * 1000), identical=int((sum(d.values()) == 0).sum()),
                   residual=float(max(np.abs(np.subtract(x, y)).max() for x, y in zip(both.residual_a, both.residual_b))))
    return out


def compare_events(ours, theirs):
    """Two associated catalogs: the events with the same picks (station, phase and time), and how far apart
    their origins are, at most and in the median."""
    def by_picks(catalog):
        return {frozenset(zip(g.network + "." + g.station, g.phase_hint, g.time)): event
                for event, g in catalog.picks.groupby("event_id")}

    a, b = by_picks(ours), by_picks(theirs)
    x, y = (c.origins.query("preferred").set_index("event_id") for c in (ours, theirs))
    pairs = [(x.loc[a[k]], y.loc[b[k]]) for k in a.keys() & b.keys()]
    apart = pd.DataFrame(dict(time=[abs((o.time - r.time).total_seconds()) for o, r in pairs],
                              horizontal=[metres(o, r) for o, r in pairs],
                              depth=[abs(o.depth - r.depth) for o, r in pairs]))
    return dict(seis_events=len(a), oracle_events=len(b), same_picks=len(pairs),
                largest=apart.max().to_dict(), median=apart.median().to_dict())


def metres(a, b):
    """The distance between two epicentres."""
    return gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0]


def as_read(catalog, workdir):
    """The catalog, stations and model as hyp2000 read them in `workdir`, from the files of seis's reference
    wrapper: the pick times from the phase cards (0.01 s), the trial hypocentres from the archive headers
    (0.01 s, 0.01 minute, 0.01 km), the station coordinates (0.0001 minute, whole metres) and the CRH
    models (0.001 km/s)."""
    workdir = Path(workdir)
    read = hypo.io.read_inputs(workdir / "seis.sta", workdir / "seis.phs")
    # Its events have numbers: 1 is the first of the catalog.
    number = dict(zip(catalog.events.event_id, (np.arange(len(catalog.events)) + 1).astype(str)))
    # The first P and the first S of a channel are on its card.
    key, picks = ["event_id", *NSLC, "phase_hint"], catalog.picks
    cards = read["catalog"].picks[[*key, "time"]].drop_duplicates(key)
    times = picks[key].assign(event_id=picks.event_id.map(number)).merge(cards, how="left", validate="m:1").time
    assert (times.to_numpy() - picks.time).abs().max() <= pd.Timedelta("5.001ms") and times.notna().all()
    trial = ["time", "latitude", "longitude", "depth"]
    rows = read["catalog"].origins.set_index("event_id").loc[catalog.origins.event_id.map(number), trial]
    catalog = catalog.replace(picks=picks.assign(time=times.to_numpy()),
                              origins=catalog.origins.assign(**{k: rows[k].to_numpy() for k in trial}))
    return catalog, read["stations"], sio.read_velocity_model(workdir / "seis_p.crh", s_source=workdir / "seis_s.crh")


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


def _located(catalog):
    """The preferred Hypoinverse origins of a catalog by event, and their arrivals."""
    origins = hypo.origin_table(catalog).query("preferred").set_index("event_id")
    return origins, catalog.arrivals[catalog.arrivals.origin_id.isin(origins.resource_id)]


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
    (origins, arrivals), (their_origins, their_arrivals) = _located(ours), _located(theirs)
    arrivals, their_arrivals = (dict(list(a.groupby("event_id"))) for a in (arrivals, their_arrivals))
    rows = []
    for event in theirs.events.event_id:
        located = [event in t.index for t in (origins, their_origins)]
        row = dict(event_id=event, seis_located=located[0], oracle_located=located[1])
        if not all(located):
            rows.append(row | dict(within=False, origin_within=False, as_printed=False, failed="located", flips=0, arrivals=0))
            continue
        o, r = origins.loc[event], their_origins.loc[event]
        x, y = arrivals[event], their_arrivals[event]
        both = x.merge(y, on=["pick_id", "phase"], suffixes=("", "_r"), validate="1:1")
        assert len(both) == len(x) == len(y) > 0
        errors, held = [0.0], False
        for k in ("horizontal_uncertainty", "depth_uncertainty"):
            if np.isnan(o[k]) != np.isnan(r[k]):  # a depth held by one program only has no uncertainty there
                held = True
            elif not np.isnan(o[k]):
                errors.append(max(abs(o[k] - r[k]) - 0.05 * r[k], 0.0))
        apart = {k: (both[k] - both[f"{k}_r"]).abs() for k in ("time_residual", "time_weight", "distance", "takeoff_angle")}
        flip = ((apart["takeoff_angle"] > tolerance["takeoff"]) & (apart["time_residual"] < 0.02)
                & ((both.takeoff_angle - 90) * (both.takeoff_angle_r - 90) < 0))
        diff = dict(horizontal=metres(o, r), depth=abs(o.depth - r.depth), time=abs((o.time - r.time).total_seconds()),
                    rms=abs(o.standard_error - r.standard_error), gap=abs(o.azimuthal_gap - r.azimuthal_gap),
                    error=max(errors), residual=apart["time_residual"].max(), weight=apart["time_weight"].max(),
                    distance=apart["distance"].max() * 111190.0,
                    azimuth=((both.azimuth - both.azimuth_r + 180) % 360 - 180).abs().max(),
                    takeoff=apart["takeoff_angle"][~flip].max() if (~flip).any() else 0.0)
        assert np.isfinite(list(diff.values())).all(), diff
        on_taper = any((a.time_residual.abs() / max(q.standard_error, floor)).between(start, end).any()
                       for q, a in ((o, x), (r, y)))
        limits = tolerance | (dict(weight=on_taper_weight) if on_taper else {})
        half = 0.5 + 1e-6  # of the last digit printed
        as_printed = (max(abs(o.latitude - r.latitude), abs(o.longitude - r.longitude)) <= half / 6000
                      and diff["depth"] <= half * 10 and diff["time"] <= half * 0.01 and diff["rms"] <= half * 0.01)
        failed = [k for k, v in diff.items() if v > limits[k] or (k == "error" and held)]
        rows.append(row | diff | dict(
            within=not failed, origin_within=not set(failed) & set(ORIGIN), as_printed=as_printed, failed=" ".join(failed),
            flips=int(flip.sum()), arrivals=len(both), on_residual_taper=on_taper, depth_held_by_one=held,
            **{f"{who}_{name}": q[k] for who, q in (("seis", o), ("oracle", r)) for name, k in (
                ("latitude", "latitude"), ("longitude", "longitude"), ("depth", "depth"), ("time", "time"),
                ("rms", "standard_error"))}))
    rows = pd.DataFrame(rows)
    failed = {k: int(rows.failed.str.split().map(lambda x, k=k: k in x).sum()) for k in ("located", *HYPO_TOLERANCE)}
    flips, compared = int(rows.flips.sum()), int(rows.arrivals.sum())
    beyond = [k for k, n in failed.items() if n] + (["up and down rays"] if flips > FLIPS * compared else [])
    both = rows[rows.seis_located & rows.oracle_located]
    return rows, dict(events=len(rows), located_by_both=len(both), events_within=int(rows.within.sum()),
                      origins_within=int(rows.origin_within.sum()), origins_as_printed=int(rows.as_printed.sum()),
                      events_beyond=failed,
                      largest={k: float(both[k].max()) for k in HYPO_TOLERANCE},
                      median={k: float(both[k].median()) for k in ORIGIN}, tolerance=tolerance,
                      weight_tolerance_on_the_residual_taper=on_taper_weight, arrivals=compared, flips=flips,
                      flips_tolerance=FLIPS * compared,
                      verdict="agrees within tolerance" if not beyond else "differs: not explained (beyond the oracle "
                              "test's limits in " + ", ".join(beyond) + ")")
