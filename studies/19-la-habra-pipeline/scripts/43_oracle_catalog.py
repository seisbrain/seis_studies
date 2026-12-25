# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the catalog stages, each on seis's own output from the stage before
(scripts/02_catalog.py), through the reference wrappers seis's oracle tests use:

1. Association: PyOcto 0.2.2 on seis's picks, their stations in seis's projection, the study's search
   volume and minima, and a file of the model's travel times from seis's eikonal solver
   (scripts/chain_oracle.py, `Associators`), beside seis's `octo.compat`, PyOcto's interface, on the
   same, in its default and its legacy mode, which undoes its deviations 1 and 2 (seis-octo PORTING.md).
   The study's own events, from `octo.associate`, stand beside PyOcto's too.
2. Location: Hypoinverse 1.41 (hyp2000) through seis.test.reference.hypoinverse on seis's Octo events,
   compared as seis's oracle test compares (chain_oracle.compare_locations) on every input as
   Hypoinverse read it (the wrapper's files; the verdict), in seis's default and legacy modes, and
   beside them the study's own run. An event beyond the tolerances in every comparison is followed
   iteration by iteration to the first thing that differs. The model has 61 layers and the original holds 20, so it is
   hyp2000 rebuilt with NLYR=64 (scripts/41_build_hyp2000.sh), checked against the unchanged build on
   the model's top 20 layers.
3. Relocation: GrowClust (the original Fortran 90) through seis.test.reference.growclust on seis's
   located catalog and seis's differential times. Then the two causes seis's PORTING.md gives for
   differences, removed one at a time and together: the original built in double precision
   (scripts/42_build_growclust_f64.sh) and seis given the original's rounded interpolated model.
4. Mechanisms: HASH v1.2 (hash_seis, seis's reference build) through seis.test.reference.hash on
   seis's polarities. Every event has more than the 500 acceptable
   mechanisms HASH keeps, so even one trial draws a random sample, and the study's 30 trials random
   depths, each program with its own random numbers: 40 runs of each (seis's seeds 0 to 39; the
   original with the events in 40 orders), compared by the eight criteria of seis-hash's own
   Monte-Carlo test (crates/seis-hash/tests/diff_mc.rs), against the original's own spread; and the
   deviations undone in two steps: where the rays end, then HASH's three bugs as well.

Writes results/oracle_catalog.json and the per-item tables oracle_octo_events.csv,
oracle_locations.csv, oracle_arrivals.csv, oracle_trace.csv, oracle_growclust.csv, oracle_hash.csv,
and the originals' results in the study's formats for
scripts/45_oracle_acceptance.py: oracle_octo_origins.csv, oracle_hypo.csv, oracle_grow.csv, oracle_mechanisms.csv.
"""

from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from obspy.geodetics import gps2dist_azimuth
import seis
from seis import core, locate, pick, source
from seis.core.geo import metres_to_degrees
import seis.associate.octo as octo
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
import seis.io as sio
import seis.waveform as wf
from seis.test.reference import growclust as ref_grow
from seis.test.reference import hash as ref_hash
from seis.test.reference import hypoinverse as ref_hypo
from seis.test.reference.growclust.core import read_catalog
from seis.test.reference.hypoinverse import formats as hypo_formats
from seis.test.reference._programs import program_path

sys.path.insert(0, str(Path(__file__).parent))
import chain_oracle as co  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
HYP2000 = STUDY / "build/hypoinverse"
GROWCLUST_F64 = STUDY / "build/growclust_f64/growclust_f64"
if not all((BIN / p).is_file() for p in ("hyp2000", "growclust", "hash_seis")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs: seis's scripts/build_reference.sh")
if not all((HYP2000 / b / "hyp2000").is_file() for b in ("nlyr20", "nlyr64")):
    raise SystemExit("run scripts/41_build_hyp2000.sh first (SEIS_SOURCE: a seis checkout)")
if not GROWCLUST_F64.is_file():
    raise SystemExit("run scripts/42_build_growclust_f64.sh first (SEIS_SOURCE: a seis checkout)")
assert co.ref_pyocto.available(), "pyocto==0.2.2"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def origins_csv(cat):
    """scripts/02_catalog.py's origins(): the preferred origins, as it writes them."""
    return cat.origins.query("preferred")[["event_id", "time", "latitude", "longitude", "depth", "method_id",
                                           "cluster_size"]].to_csv(index=False)


# --- seis, as scripts/02_catalog.py ran it ------------------------------------------------------
inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=z, vp=vp, vs=vp / 1.73)
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str}, parse_dates=["time"],
                    usecols=["resource_id", "network", "station", "location", "channel", "phase_hint", "time"])
options = dict(depth_max=25000.0, min_picks=8, min_p_picks=4, min_s_picks=2)
work = Path(tempfile.mkdtemp(prefix="seis-octo-"))  # PyOcto's table files
events = octo.associate(picks, inv, model, **options).catalog
assert origins_csv(events) == (OUT / "octo.csv").read_text()
assert events.picks[["event_id", "resource_id", "station", "phase_hint", "time"]].to_csv(index=False) == (
    OUT / "assignments.csv").read_text()
located = hypo.locate(events, inv, model).catalog
assert origins_csv(located) == (OUT / "hypo.csv").read_text()
st = seis.spool(DATA / "waveforms.mseed")
windows = [w for phase in ("P", "S") for w in wf.trim_to(st, located, phase=phase, pre=2.0, post=3.0)]
filtered = seis.Spool(windows).pass_filter(time=(2.0, 12.0)).load()
ct = locate.catalog_differential_times(located)
cc = wf.correlation_differential_times(located, filtered, pre=0.25, post=0.75, max_lag=0.2)
strong = cc[cc.cc >= 0.6]
times = pd.concat([ct, strong])
GROW = dict(fill_cc=0.0, min_good_cc=0.6, min_obs=3)
relocated = grow.relocate(located, inv, model, differential_times=times, seed=1, **GROW).catalog
assert origins_csv(relocated) == (OUT / "grow.csv").read_text()
del windows, filtered
polar = pick.polarity(st.select(channel="*Z"), located, pick_uncertainty=0.02, pick_offset=0.0)
assert polar.picks[["event_id", "station", "time", "phase_hint", "polarity"]].to_csv(index=False) == (
    OUT / "polarity.csv").read_text()
YHS = dict(bad_fraction=0.05, max_station_distance=120000.0, max_takeoff_gap=90, max_azimuthal_gap=360, n_trials=30,
           min_picks=5, settings=dict(dang=5.0, cangle=45.0, prob_max=0.1))
solutions = hash.focal_mechanisms(polar, inv, model, **YHS).catalog
MECH = ["event_id", "strike_1", "dip_1", "rake_1", "quality", "misfit", "station_polarity_count"]
assert solutions.focal_mechanisms.query("preferred")[MECH].to_csv(index=False) == (OUT / "hash.csv").read_text()
del st


# --- 1. Association: PyOcto 0.2.2 on seis's picks -----------------------------------------------
stage_octo = co.Associators(picks, inv, model, work, **options)
sliced = octo.associate(picks, inv, model, **options, settings=dict(time_before=stage_octo.TIME_BEFORE)).catalog
assert origins_csv(sliced) == (OUT / "octo.csv").read_text()
pyocto = stage_octo.pyocto()
same = picks.groupby(["network", "station", "phase_hint", "time"]).ngroup().to_numpy()
association = dict(default=co.compare_octo(stage_octo.seis(), pyocto, same),
                   legacy_pyocto=co.compare_octo(stage_octo.seis(legacy=True), pyocto, same))
# seis-octo PORTING.md, "Differential tests and tolerances": default mode, the number of events within
# 1 %, at least 95 % of them with the same picks, and those within 1e-6 s and 1e-6 km; legacy mode
# bit-identical.
for mode, x in association.items():
    legacy = mode == "legacy_pyocto"
    n = max(x["seis_events"], x["oracle_events"])
    limits = {"event count": (0 if legacy else max(1, n // 100), abs(x["seis_events"] - x["oracle_events"])),
              "origin time, s": (0 if legacy else 1e-6, x.get("time", 0.0)),
              "epicentre, m": (0 if legacy else 1e-3, x.get("horizontal", 0.0)),
              "depth, m": (0 if legacy else 1e-3, x.get("depth", 0.0)),
              "residual, s": (0 if legacy else 1e-6, x.get("residual", 0.0))}
    x["limits"] = {k: dict(tolerance=t, observed=o, met=bool(o <= t)) for k, (t, o) in limits.items()}
    need = n if legacy else 0.95 * n
    x["limits"]["events with the same picks"] = dict(tolerance=need, observed=x["same_picks"],
                                                     met=bool(x["same_picks"] >= need))
    x["verdict"] = ("identical" if x["identical"] == x["seis_events"] == x["oracle_events"] and x["residual"] == 0
                    and x["seis_assignments"] == x["oracle_assignments"]
                    else "agrees within tolerance" if all(v["met"] for v in x["limits"].values())
                    else "differs: not explained")
# The study's own events: `octo.associate` makes its tables of travel times itself, with nodes 1 km apart;
# and its events with nodes as far apart as in PyOcto's file.
fine_nodes = octo.associate(picks, inv, model, **options, settings=dict(delta=stage_octo.DELTA * 1000)).catalog
for name, catalog in (("study", events), ("study_with_fine_nodes", fine_nodes)):
    x = association[name] = co.compare_events(catalog, stage_octo.catalog(pyocto))
    n = max(x["seis_events"], x["oracle_events"])
    x["limits"] = {k: dict(tolerance=t, observed=o, met=bool(o <= t)) for k, t, o in (
        ("event count", max(1, n // 100), abs(x["seis_events"] - x["oracle_events"])),
        ("origin time, s", 1e-6, x["largest"]["time"]), ("epicentre, m", 1e-3, x["largest"]["horizontal"]),
        ("depth, m", 1e-3, x["largest"]["depth"]))}
    x["limits"]["events with the same picks"] = dict(tolerance=0.95 * n, observed=x["same_picks"],
                                                     met=bool(x["same_picks"] >= 0.95 * n))
    x["outcome"] = f"{sum(v['met'] for v in x['limits'].values())} of {len(x['limits'])} limits met"
association.update(stations=len(stage_octo.stations), picks=len(picks), time_before=stage_octo.settings["time_before"])
association["verdict_is_of"] = ("default: the searches on one file of travel times, not the study's own catalog, "
                                "whose numbers are in study")
# PyOcto's events in the form of the study's octo.csv, for scripts/45_oracle_acceptance.py.
stage_octo.catalog(pyocto).origins[["event_id", "time", "latitude", "longitude", "depth"]].to_csv(
    OUT / "oracle_octo_origins.csv", index=False)
pyocto[0].assign(picks=pyocto[1].sort_values("pick_idx").groupby("event_idx").pick_idx.agg(list)).to_csv(
    OUT / "oracle_octo_events.csv", index=False)


# --- 2. Location: Hypoinverse 1.41, rebuilt for 61 layers ---------------------------------------
def hyp2000(catalog, build="nlyr64", velocity_model=None, workdir=None, commands=()):
    """The reference wrapper with `build`'s hyp2000 first on its path and the wrapper's 20-layer check
    raised to 64 for that build."""
    folder = HYP2000 / build
    saved = os.environ.get("SEIS_BIN_DIR", ""), hypo_formats.MAX_CRH_LAYERS
    os.environ["SEIS_BIN_DIR"] = os.pathsep.join([str(folder), saved[0]])
    hypo_formats.MAX_CRH_LAYERS = 20 if build == "nlyr20" else 64
    try:
        assert program_path("hyp2000").resolve().parent == folder.resolve()
        return ref_hypo.locate(catalog, inv, model if velocity_model is None else velocity_model, workdir=workdir,
                               commands=commands)
    finally:
        os.environ["SEIS_BIN_DIR"], hypo_formats.MAX_CRH_LAYERS = saved


# The verdict is that of seis on every input as Hypoinverse read it: the pick times, the trial origins,
# the stations and the model of the wrapper's files (chain_oracle.as_read), with the top of the model
# at the stations, where Hypoinverse has it (chain_oracle.below_stations), the only runs in
# which both programs have the same input; in the default mode, and in legacy mode, which reverts the
# documented deviations. An event beyond the tolerances is explained if legacy mode is within them of
# the original, or of the original compiled in double precision with exact angle constants; an event left
# over is followed step by step in both (trace), and counted as traced only if the first time or azimuth that differs is a
# travel time next to a hundredth of a second. Beside them the study's own run, on seis's inputs in full:
# how far the published locations are from the original's.
EVERY = "every input as Hypoinverse read it"
DOUBLE = f"{EVERY}, legacy, against the original in double precision"
# Legacy mode and the original cut travel times to 0.01 s, so a time next to a hundredth can fall either way
# (seis-hypoinverse PORTING.md, "Single precision in the original"): NEXT_TO s from it.
NEXT_TO = 1e-3
FIRST_STOP = 5  # the first iteration that can be the last (Hypoinverse's itrdis and itrres are 4)
READING = re.compile(r"^ (.{4}).{9}(.{15}).*? ([PS])\s+\d+\.\d+\s+-?\d+\.\d+\s+(\d+\.\d+)\s+0\.00\s+-?\d+\.\d+.\s*(\d+\.\d+)")


def original_iterations(catalog):
    """Every iteration of the double-precision original on one event, from the listing it prints with KPR 6:
    the origin's second, and per reading the travel time, the azimuth and the weight."""
    with tempfile.TemporaryDirectory() as wd:
        end = hyp2000(catalog, build="double", workdir=wd, commands=["KPR 6"])
        lines = (Path(wd) / "seis.prt").read_text().splitlines()
    second, rows, number, station = {}, [], 0, ""
    for line, after in zip(lines, [*lines[1:], ""]):
        if line.startswith("  I ORIGIN"):
            number = int(after[:3])
            second[number] = float(after.split()[1])
        found = READING.match(line)
        if found:
            station = found[1].strip() if found[3] == "P" else station  # an S stands below its station's P
            if found[3] == "P":
                azimuth = int(found[2].split()[-2])
            rows.append(dict(iteration=number, station=station, phase=found[3], original_time=float(found[4]),
                             original_azimuth=azimuth, original_weight=float(found[5])))
    assert number > 0 and len(rows) == number * len(catalog.picks)
    return second, pd.DataFrame(rows), end


def readings(result):
    """The preferred origin of a location of one event, and per reading the calculated travel time, distance
    (m), azimuth and weight."""
    o = hypo.origin_table(result).query("preferred").iloc[0]
    a = result.arrivals[result.arrivals.origin_id == o.resource_id].merge(
        result.picks[["resource_id", "station", "phase_hint", "time"]], left_on="pick_id", right_on="resource_id")
    a["seconds"] = (a.time - o.time).dt.total_seconds() - a.time_residual
    a["metres"] = a.distance / metres_to_degrees(1.0)
    return o, a.set_index(["station", "phase_hint"])[["seconds", "metres", "azimuth", "time_weight"]]


def uncut_time(event, o, station, phase, distance):
    """An estimate of a travel time before legacy mode cuts it, computed again outside its run: from the default mode, which does not cut, started at `o`
    and held there (steps of a millimetre), with the station moved to legacy's `distance` (legacy mode
    rounds its coordinates)."""
    catalog, stations, layers = files
    layers, stations = layers.to_frame(), stations.copy()
    layers["depth_min"] -= layers.depth_min.iloc[0]
    datum = hypo.origin_table(hypo.locate(event, stations, layers).catalog).depth_datum.iloc[0]
    layers["depth_min"] -= datum
    start = event.replace(origins=event.origins.assign(time=o.time, latitude=o.latitude, longitude=o.longitude,
                                                       depth=o.model_depth - datum))
    for _ in range(4):
        held, rows = readings(hypo.locate(start, stations, layers, settings=dict(dxmax=1e-3, dzmax=1e-3, dquit=1e5)).catalog)
        row, here = rows.loc[(station, phase)], stations.station == station
        short, angle = distance - row.metres, np.radians(row.azimuth)
        stations.loc[here, "latitude"] += short * np.cos(angle) / 110920
        stations.loc[here, "longitude"] += short * np.sin(angle) / 92450
    assert abs(short) < 0.01 and abs(held.model_depth - o.model_depth) < 0.01
    return float(row.seconds)


def trace(event_id):
    """The first step at which seis's legacy mode and the double-precision original differ on an event. seis
    returns only its last iteration, so it is stopped at each one that can be the last, by a looser and
    looser limit on the change of the RMS (`drqt`), which changes nothing before the stop."""
    catalog, stations, layers = files
    one = catalog.select(event_id)
    second, theirs, end = original_iterations(events.select(event_id))
    saved = double_located.select(event_id).origins.query("preferred").iloc[0]
    end = end.origins.query("preferred").iloc[0]
    assert (end.time, end.latitude, end.longitude, end.depth) == (saved.time, saved.latitude, saved.longitude, saved.depth)
    tables, origins, last = [], {}, None
    for limit in np.geomspace(0.3, 0.001, 400):
        o, rows = readings(hypo.legacy.locate(one, stations, layers, settings=dict(drqt=float(limit), dquit=1e-6)).catalog)
        if last is not None and o.time == last:
            continue
        last, number = o.time, FIRST_STOP + len(origins)
        origins[number] = o
        if number not in second:
            break
        tables.append(theirs[theirs.iteration == number].merge(rows.reset_index().rename(columns=dict(
            phase_hint="phase", seconds="seis_time", azimuth="seis_azimuth", time_weight="seis_weight", metres="distance")),
            on=["station", "phase"], validate="1:1"))
        assert len(tables[-1]) == len(one.picks) and abs(second[number] - o.time.second - o.time.microsecond / 1e6) < 0.02
    table = pd.concat(tables).assign(event_id=event_id)
    table["seis_time"] = table.seis_time.round(2)  # cut to 0.01 s
    table["differs"] = ((table.seis_time - table.original_time).abs() > 0.005) | (table.seis_azimuth != table.original_azimuth)
    first = table[table.differs & (table.iteration == table.iteration[table.differs].min())]
    stopped, _ = readings(hypo.legacy.locate(one, stations, layers).catalog)
    seis_last = [n for n, o in origins.items() if o.time == stopped.time and o.model_depth == stopped.model_depth]
    out = dict(last_iteration=dict(seis=seis_last, original=max(second)), iterations_compared=sorted(int(i) for i in table.iteration.unique()), readings=len(one.picks), differ=[])
    for r in first.itertuples():
        full = uncut_time(one, origins[r.iteration], r.station, r.phase, r.distance)
        out["differ"].append(dict(
            iteration=int(r.iteration), station=r.station, phase=r.phase, seis_time=float(r.seis_time),
            original_time=r.original_time, seis_azimuth=float(r.seis_azimuth), original_azimuth=int(r.original_azimuth),
            seis_time_uncut_computed_again=full, from_a_hundredth=abs(full - round(full, 2))))
    at = table[table.iteration == first.iteration.iloc[0]] if len(first) else table[:0]
    out["weights_that_differ_there_as_printed"] = [
        dict(station=r.station, phase=r.phase, seis=float(r.seis_weight), original=r.original_weight)
        for r in at.itertuples() if abs(r.seis_weight - r.original_weight) > 0.00501]
    out["first_difference_is_a_time_next_to_a_hundredth"] = bool(out["differ"]) and first.iteration.iloc[0] > FIRST_STOP and all(
        x["seis_azimuth"] == x["original_azimuth"] and x["from_a_hundredth"] <= NEXT_TO for x in out["differ"])
    return out, table


with tempfile.TemporaryDirectory() as wd:
    oracle_located = hyp2000(events, workdir=wd)
    double_located = hyp2000(events, build="double")
    files = co.as_read(events, wd)
runs = {("seis's own inputs", "default"): located, (EVERY, "default"): co.below_stations(*files),
        (EVERY, "legacy"): hypo.legacy.locate(*files).catalog}
location, per_event, arrivals = dict(events=len(events.events)), [], []
for (inputs, mode), result in runs.items():
    rows, location[f"{inputs}, {mode}"] = co.compare_locations(result, oracle_located, legacy=mode == "legacy")
    per_event.append(rows.assign(inputs=inputs, mode=mode))
    arrivals.append(co.arrivals_table(result, oracle_located).assign(inputs=inputs, mode=mode))
location["seis's own inputs, default"].update(
    verdict="none: not the original's input (its phase cards hold 0.01 s, its trials and model are rounded, and its model begins "
            "at the stations, not at sea level)")
every = location[f"{EVERY}, default"]
rows, location[DOUBLE] = co.compare_locations(runs[EVERY, "legacy"], double_located, legacy=True)
per_event.append(rows.assign(inputs=EVERY, mode="legacy, against double precision"))
within = {r["mode"].iloc[0] if r["inputs"].iloc[0] == EVERY else "own": set(r.event_id[r.within]) for r in per_event}
open_events = sorted(set(per_event[0].event_id) - within["default"] - within["legacy"] - within["legacy, against double precision"])
when = located.origins.query("preferred").set_index("event_id").time.dt.strftime("%Y-%m-%d %H:%M:%S")
traced = {e: trace(e) for e in open_events}
if traced:
    pd.concat([t for _, t in traced.values()]).to_csv(OUT / "oracle_trace.csv", index=False)
traced = {e: dict(time=when[e], **x) for e, (x, _) in traced.items()}
open_events = [e for e in open_events if not traced[e]["first_difference_is_a_time_next_to_a_hundredth"]]
location["explained"] = dict(events=len(events.events), within_default=len(within["default"]), within_legacy=len(within["legacy"]),
                             within_legacy_double_precision=len(within["legacy, against double precision"]),
                             traced=traced, not_explained=open_events)
location["verdict"] = (
    every["verdict"] if not every["verdict"].startswith("differs") else
    f"differs: not explained ({len(open_events)} events beyond the oracle test's tolerances in every comparison)" if open_events else
    f"differs: documented deviation (seis-hypoinverse PORTING.md: {len(events.events) - len(traced)} of {len(events.events)} "
    "events are within the oracle test's tolerances in at least one comparison, in "
    "default mode, in legacy mode, or in legacy mode against the original in double precision"
    + (f"; {len(traced)} is within them in none and was traced: the first travel time or azimuth seen to differ is a time next "
       "to a hundredth of a second, where both programs cut it, which is probably the cause)" if traced else ")"))
# The rebuild changes nothing else: on the model's top 20 layers, the unchanged build (as seis's
# scripts/build_reference.sh builds it and as 41_ builds it) and the NLYR=64 build write the same archive.
top20 = seis.LayeredModel(depth_min=z[:20], vp=vp[:20], vs=vp[:20] / 1.73)
arcs = {}
for build in ("reference", "nlyr20", "nlyr64"):
    with tempfile.TemporaryDirectory() as wd:
        if build == "reference":
            saved = hypo_formats.MAX_CRH_LAYERS
            ref_hypo.locate(events, inv, top20, workdir=wd)
            assert hypo_formats.MAX_CRH_LAYERS == saved
        else:
            hyp2000(events, build=build, velocity_model=top20, workdir=wd)
        arcs[build] = (Path(wd) / "seis.arc").read_bytes()
location["rebuild_check"] = dict(
    model="the study's model cut to its top 20 layers", builds=list(arcs),
    same_archive=arcs["reference"] == arcs["nlyr20"] == arcs["nlyr64"],
    archive=dict(sha256=hashlib.sha256(arcs["nlyr64"]).hexdigest(), bytes=len(arcs["nlyr64"])),
    binary_sha256={b: hashlib.sha256(((BIN if b == "reference" else HYP2000 / b) / "hyp2000").read_bytes()).hexdigest()
                   for b in arcs},
    compiler=subprocess.run([os.environ.get("FC", "gfortran"), "--version"], capture_output=True, text=True,
                            check=True).stdout.splitlines()[0])
assert location["rebuild_check"]["same_archive"]
pd.concat(per_event).to_csv(OUT / "oracle_locations.csv", index=False)
pd.concat(arrivals).to_csv(OUT / "oracle_arrivals.csv", index=False)
# The original's origins in the form of the study's hypo.csv, for scripts/45_oracle_acceptance.py.
oracle_origins = oracle_located.origins.query("preferred")
assert oracle_origins.event_id.is_unique and set(oracle_origins.event_id) == set(events.events.event_id)
oracle_origins[["event_id", "time", "latitude", "longitude", "depth", "method_id"]].to_csv(OUT / "oracle_hypo.csv",
                                                                                            index=False)


# --- 3. Relocation: GrowClust on seis's located catalog and differential times ------------------
objects = core.to_catalog(located)


def growclust(program=None):
    """The original GrowClust through the wrapper, with the study's settings and `program` (default:
    seis's reference build) as its growclust. Per event its position and whether it moved (a cluster
    of two or more); and the interpolated model the program wrote (vzfine.txt) with the datum it
    measures depths from (m above sea level)."""
    saved = os.environ.get("SEIS_BIN_DIR", "")
    try:
        with tempfile.TemporaryDirectory() as wd, tempfile.TemporaryDirectory() as bin_dir:
            if program is not None:
                (Path(bin_dir) / "growclust").symlink_to(program.resolve())
                os.environ["SEIS_BIN_DIR"] = os.pathsep.join([bin_dir, saved])
            assert program_path("growclust").resolve() == (program or BIN / "growclust").resolve()
            ref_grow.relocate(objects, inv, model, differential_times=times, workdir=wd, **GROW)
            out = read_catalog(Path(wd) / "out.growclust_cat")
            vzfine = (Path(wd) / "vzfine.txt").read_text()
            elevations = [float(x.split()[3]) for x in (Path(wd) / "stlist.txt").read_text().splitlines() if x.strip()]
    finally:
        os.environ["SEIS_BIN_DIR"] = saved
    ids = [str(e.resource_id) for e in objects]
    out = out[out.evid.between(1, len(ids))]
    table = pd.DataFrame(dict(event_id=[ids[i - 1] for i in out.evid], relocated=out.n_branch.gt(1).to_numpy(),
                              cluster=out.cluster.to_numpy(), latitude=out.latitude.to_numpy(),
                              longitude=out.longitude.to_numpy(), depth=out.depth.to_numpy() * 1000))
    return table.set_index("event_id"), vzfine, float(np.mean(elevations))


def seis_growclust(result):
    o = result.origins.query("preferred").set_index("event_id")
    return pd.DataFrame(dict(relocated=o.method_id.str.endswith("growclust"), cluster=o.cluster_size,
                             latitude=o.latitude, longitude=o.longitude, depth=o.depth))


# The causes seis's PORTING.md gives for differences from the original (deviations 1 and 2), removed
# one at a time and together: the original built in double precision (scripts/42_build_growclust_f64.sh),
# and seis given the original's interpolated model as the original rounds it (vzfine.txt, depths from
# the mean station elevation, the datum of GrowClust's station list format 2).
original_grow, vzfine, datum = growclust()
f64_grow, vzfine_f64, _ = growclust(program=GROWCLUST_F64)
assert vzfine_f64 == vzfine, "the double-precision build writes the same rounded model"
with tempfile.TemporaryDirectory() as wd:
    (Path(wd) / "vzfine.txt").write_text(vzfine)
    # Its depths are below that datum, seis's below sea level.
    fine = sio.read_velocity_model(Path(wd) / "vzfine.txt", "growclust.vzmodel").to_frame()
rounded = seis.GradientModel(depth=fine.depth - datum, vp=fine.vp, vs=fine.vs)
seis_rounded = seis_growclust(grow.relocate(located, inv, rounded, differential_times=times, seed=1, **GROW).catalog)
mine_grow = seis_growclust(relocated)
pairs = {"original": (mine_grow, original_grow),
         "original in double precision": (mine_grow, f64_grow),
         "original, seis given its rounded model": (seis_rounded, original_grow),
         "original in double precision, seis given its rounded model": (seis_rounded, f64_grow)}


def printed_distances(m):
    """The differences of seis-growclust's own differential tests (`compare_catalogs`, crates/
    seis-growclust/tests/common/mod.rs): between the printed catalogs (1e-5 degrees, 1 m), on a flat
    Earth of DEGKM km per degree; horizontal and vertical, m."""
    lat, lon = m.latitude.round(5), m.longitude.round(5)
    dlat, dlon = lat - m.latitude_oracle.round(5), (lon - m.longitude_oracle.round(5)) * np.cos(np.radians(lat))
    return (np.hypot(dlat, dlon) * 111.1949266 * 1000).to_numpy(), (
        (m.depth / 1000).round(3) - (m.depth_oracle / 1000).round(3)).abs().to_numpy() * 1000


def ranked(values, q):
    """Its percentile (`CatalogDiff::pct`): the value of the nearest rank, no interpolation."""
    return float(np.sort(values)[int(np.floor(q / 100 * (len(values) - 1) + 0.5))])


grow_rows, relocation = [], {}
for name, (mine, theirs) in pairs.items():
    assert set(mine.index) == set(theirs.index) == set(located.events.event_id)
    m = mine.join(theirs, rsuffix="_oracle")
    ph, pv = printed_distances(m)
    h = np.array([gps2dist_azimuth(a, b, c, d)[0] for a, b, c, d in
                  zip(m.latitude, m.longitude, m.latitude_oracle, m.longitude_oracle)])
    v = (m.depth - m.depth_oracle).abs().to_numpy()
    both = (m.relocated & m.relocated_oracle).to_numpy()
    relocation[name] = dict(events=len(m), seis_relocated=int(m.relocated.sum()),
                            oracle_relocated=int(m.relocated_oracle.sum()),
                            same_relocated=int((m.relocated == m.relocated_oracle).sum()),
                            largest_horizontal_m=float(h.max()), largest_vertical_m=float(v.max()),
                            largest_horizontal_relocated_m=float(h[both].max()) if both.any() else 0.0,
                            largest_vertical_relocated_m=float(v[both].max()) if both.any() else 0.0,
                            median_horizontal_relocated_m=float(np.median(h[both])) if both.any() else 0.0,
                            median_vertical_relocated_m=float(np.median(v[both])) if both.any() else 0.0,
                            same_printed_position=int(((m.latitude.round(5) == m.latitude_oracle.round(5))
                                                       & (m.longitude.round(5) == m.longitude_oracle.round(5))
                                                       & ((m.depth / 1000).round(3) == (m.depth_oracle / 1000).round(3))
                                                       ).sum()),
                            percentiles={f"p{q}": dict(horizontal_m=ranked(ph, q), vertical_m=ranked(pv, q))
                                         for q in (50, 90, 99)},
                            within_one_printed_digit=int(np.sum(
                                ((m.latitude - m.latitude_oracle).abs() <= 1.0001e-5).to_numpy()
                                & ((m.longitude - m.longitude_oracle).abs() <= 1.0001e-5).to_numpy() & (v <= 1.0001))))
    grow_rows.append(m.assign(run=name, horizontal=h, vertical=v).reset_index())
# seis-growclust PORTING.md, "Tolerances": against the single-precision original, over all events (in the
# statistic of its tests: `printed_distances`, `ranked`), p50 at most 1.5 m, p90 at most 30 m and 60 m,
# p99 at most 75 m and 600 m (horizontal, vertical), at most 0.5 % of the events relocated differently;
# against the double-precision original with the original's rounded model, one unit in the last printed
# digit (1e-5 degrees, 1 m).
x = relocation["original"]
x["limits"] = {k: dict(tolerance=t, observed=o, met=bool(o <= t)) for k, t, o in (
    ("p50 horizontal, m", 1.5, x["percentiles"]["p50"]["horizontal_m"]),
    ("p50 vertical, m", 1.5, x["percentiles"]["p50"]["vertical_m"]),
    ("p90 horizontal, m", 30.0, x["percentiles"]["p90"]["horizontal_m"]),
    ("p90 vertical, m", 60.0, x["percentiles"]["p90"]["vertical_m"]),
    ("p99 horizontal, m", 75.0, x["percentiles"]["p99"]["horizontal_m"]),
    ("p99 vertical, m", 600.0, x["percentiles"]["p99"]["vertical_m"]),
    ("relocated differently, %", 0.5, 100 * (x["events"] - x["same_relocated"]) / x["events"]))}
y = relocation["original in double precision, seis given its rounded model"]
y["limits"] = {k: dict(tolerance=y["events"], observed=y[c], met=y[c] == y["events"]) for k, c in (
    ("events within one printed digit", "within_one_printed_digit"), ("relocated by both or neither", "same_relocated"))}
pd.concat(grow_rows).to_csv(OUT / "oracle_growclust.csv", index=False)
# The original's relocated catalog in the form of the study's grow.csv (an event it did not move
# keeps seis's Hypoinverse origin, as in seis's catalog), for scripts/45_oracle_acceptance.py.
kept = pd.read_csv(OUT / "hypo.csv").set_index("event_id")
assert set(original_grow.index) == set(kept.index)
oracle_grow = original_grow.reindex(kept.index)
pd.DataFrame(dict(
    latitude=oracle_grow.latitude.where(oracle_grow.relocated, kept.latitude),
    longitude=oracle_grow.longitude.where(oracle_grow.relocated, kept.longitude),
    depth=oracle_grow.depth.where(oracle_grow.relocated, kept.depth),
    method_id=np.where(oracle_grow.relocated, "smi:local/seis/method/growclust", kept.method_id)),
    index=kept.index).reset_index().to_csv(OUT / "oracle_grow.csv", index=False)
relocation["differential_times"] = dict(catalog=len(ct), correlation=len(strong), measured=len(cc))
relocation["verdict"] = (
    "agrees within tolerance" if all(v["met"] for v in x["limits"].values()) else
    "differs: documented deviation (seis-growclust PORTING.md deviations 1 and 2, the original's single precision "
    "and its rounded interpolated model: with both removed every event is within one printed digit and "
    "relocated by both or neither)"
    if all(v["met"] for v in y["limits"].values()) else "differs: not explained")


# --- 4. Mechanisms: HASH v1.2 on seis's polarities ----------------------------------------------
# Every event has more acceptable mechanisms than the 500 HASH keeps, so even one trial draws a random
# sample of them, and 30 trials draw random depths: each program uses its own random numbers (seis-hash
# PORTING.md, deviations 8 and 9). So each program runs many times, and seis is compared with the original
# as each is with itself: seis with seeds 0, 1, ...; the original with its events in another order, since
# it draws from two streams that run through the whole input: RAN_NORM for the depths of the trials (30
# trials: 29 draws for each event, before its polarities are counted), and `rand(0)` for the 500 mechanisms
# kept.
# Order 0 is the study's, the others are seeded random permutations. Seed 0 is the study's run.
REALIZATIONS = 40
ONE_TRIAL = 20
COLUMNS = ["strike_1", "dip_1", "rake_1", "quality", "probability", "n_acceptable", "station_polarity_count",
           "misfit"]
SDR = ["strike_1", "dip_1", "rake_1"]
LEGACY = "seis, legacy"


def solve(focal_mechanisms, stations=None, **kw):
    """Each solved event's preferred mechanism from seis's `focal_mechanisms`, its legacy one or the reference
    wrapper's, with the mean of its two plane uncertainties, which both write, in whole degrees, into the
    mechanism's comment."""
    result = focal_mechanisms(velocity_model=model, stations=inv if stations is None else stations, **kw)
    table = getattr(result, "catalog", result).focal_mechanisms.query("preferred").set_index("event_id")
    assert table.index.is_unique
    planes = table.comments.str[0].str.extract(r"fault plane uncertainty (\d+) deg; auxiliary plane uncertainty (\d+) deg")
    assert planes.notna().all(axis=None)
    return table[COLUMNS].assign(plane_uncertainty=planes.astype(float).mean(axis=1))


def reordered(cat, k):
    """The polarity catalog with its events in order `k`: the study's (0), or a seeded random permutation
    (every other table as it is)."""
    if not k:
        return cat
    order = np.random.default_rng(k).permutation(len(cat.events))
    return cat.replace(events=cat.events.iloc[order].reset_index(drop=True))


def rotations(a, b):
    """The mechanisms of the events both solved, joined, with the rotation between them (degrees)."""
    m = a.join(b, rsuffix="_oracle", how="inner")
    return m.assign(rotation=source.kagan_angle(*(m[c].to_numpy(float) for c in SDR),
                                                *(m[f"{c}_oracle"].to_numpy(float) for c in SDR)))


def difference(a, b):
    """`diff` of diff_mc.rs: two runs compared over the events both solved, with the events whose grades
    differ, and the events only one of them solved."""
    m = rotations(a, b)
    return dict(rotation=m.rotation.to_numpy(), probability=(m.probability - m.probability_oracle).to_numpy(),
                plane_uncertainty=(m.plane_uncertainty - m.plane_uncertainty_oracle).to_numpy(),
                grades=int((m.quality != m.quality_oracle).sum()), failures=len(a.index.symmetric_difference(b.index)))


def averaged(differences):
    """The statistics of diff_mc.rs of each pair of runs, averaged over the pairs."""
    statistics = dict(median_rotation=lambda d: np.median(d["rotation"]), mean_rotation=lambda d: np.mean(d["rotation"]),
                      probability=lambda d: np.mean(np.abs(d["probability"])),
                      plane_uncertainty=lambda d: np.mean(np.abs(d["plane_uncertainty"])),
                      grades=lambda d: d["grades"], failures=lambda d: d["failures"])
    return {k: float(np.mean([f(d) for d in differences])) for k, f in statistics.items()} | dict(pairs=len(differences))


def monte_carlo(runs_r, runs_o):
    """seis's runs `runs_r` against the original's `runs_o` by the eight criteria of diff_mc.rs, its two runs
    of each program extended to `len(runs_r)`. The spread: the statistics of run k of one against run k of
    the other, averaged, at most 1.25 times those of the original's run k + 1 against its run k, plus 1
    degree (median and mean rotation), 0.01 (mean absolute difference of the probabilities) and 0.5 degrees
    (of the mean plane uncertainties); grades and failures that differ in at most 2 and 1 events more. The
    bias: the mean over the events of the difference between the programs' means over their runs, of
    probability and plane uncertainty, within 3 standard errors. Under equal distributions a run has the
    variance s^2 for an event, the difference of two runs of a program 2 s^2, and the difference between
    the means of n runs of each 2 s^2 / n; s^2 comes from the differences within each program (for two
    runs, the test's own formula)."""
    itself, own = ([difference(b, a) for a, b in zip(x, x[1:])] for x in (runs_o, runs_r))
    noise, observed = averaged(itself), averaged([difference(r, o) for r, o in zip(runs_r, runs_o, strict=True)])
    limits = {name: dict(tolerance=1.25 * noise[k] + allowance, observed=observed[k]) for name, k, allowance in (
        ("median rotation, degrees", "median_rotation", 1.0), ("mean rotation, degrees", "mean_rotation", 1.0),
        ("probability difference", "probability", 0.01), ("plane uncertainty difference, degrees", "plane_uncertainty", 0.5))}
    limits |= {name: dict(tolerance=noise[k] + allowance, observed=observed[k]) for name, k, allowance in (
        ("grade disagreements", "grades", 2.0), ("failure disagreements", "failures", 1.0))}
    bias = {}
    for k in ("probability", "plane_uncertainty"):
        means = [pd.concat([r[k] for r in runs], axis=1, join="inner").mean(axis=1) for runs in (runs_r, runs_o)]
        per_event = (means[0] - means[1]).dropna()
        variance = [np.std(np.concatenate([d[k] for d in x]), ddof=1) ** 2 for x in (itself, own)]
        error = float(np.sqrt(sum(variance) / 2 / len(runs_r) / len(per_event)))
        bias[k] = dict(mean=float(per_event.mean()), standard_error=error, events=len(per_event))
        limits[f"{k.replace('_', ' ')} bias, standard errors"] = dict(tolerance=3.0, observed=abs(bias[k]["mean"]) / error)
    for v in limits.values():
        v["met"] = bool(v["observed"] <= v["tolerance"])
    return {"the original against itself": noise, "seis against itself": averaged(own), "against the original": observed,
            "bias": bias, "limits": limits, "limits_met": sum(v["met"] for v in limits.values()), "of": len(limits)}


settings = {k: v for k, v in YHS.items() if k != "n_trials"}
hash_runs = {}
for trials, n, count in (("one trial", 1, ONE_TRIAL), ("30 trials", YHS["n_trials"], REALIZATIONS)):
    kw = dict(settings, n_trials=n)
    hash_runs[trials] = {
        "seis": [solve(hash.focal_mechanisms, catalog=polar, seed=k, **kw) for k in range(count)],
        LEGACY: [solve(hash.legacy.focal_mechanisms, catalog=polar, seed=k, **kw) for k in range(count)],
        "original": [solve(ref_hash.focal_mechanisms, catalog=reordered(polar, k), **kw) for k in range(count)]}
    for runs_ in hash_runs[trials].values():  # every run drew other numbers
        assert len({x.sort_index().to_csv() for x in runs_}) == count
# Deviation 29 alone undone: seis's default mode traces the rays to the mean elevation of the stations and
# uses their elevations for nothing else, so with all at sea level it traces them to the model's first
# depth, as the original does.
AT_SEA_LEVEL = "seis, rays to the model's first depth"
at_sea_level = [solve(hash.focal_mechanisms, core.channel_table(inv).assign(elevation=0.0, depth=0.0), catalog=polar,
                      seed=k, **settings, n_trials=YHS["n_trials"]) for k in range(REALIZATIONS)]
one_seis = hash_runs["one trial"]["seis"]
mc_seis, mc_legacy, mc_oracle = hash_runs["30 trials"].values()
assert mc_seis[0].reset_index()[MECH].to_csv(index=False) == (OUT / "hash.csv").read_text()  # seed 0: the study's
hash_rows = []
for trials, programs in hash_runs.items():
    for name in ("seis", LEGACY):
        for k, (x, y) in enumerate(zip(programs[name], programs["original"])):
            hash_rows.append(rotations(x, y).assign(run=name.replace("seis", trials), realization=k).reset_index())
for k, (x, y) in enumerate(zip(at_sea_level, mc_oracle, strict=True)):
    hash_rows.append(rotations(x, y).assign(run=AT_SEA_LEVEL.replace("seis", "30 trials"), realization=k).reset_index())
pd.concat(hash_rows, ignore_index=True).to_csv(OUT / "oracle_hash.csv", index=False)
# Every realization's preferred mechanisms, in the form of the study's hash.csv (and the mean plane
# uncertainty), for scripts/45_oracle_acceptance.py.
pd.concat([x.reset_index()[[*MECH, "probability", "plane_uncertainty"]].assign(program=name, realization=k)
           for name, runs_ in hash_runs["30 trials"].items() for k, x in enumerate(runs_)]).to_csv(
    OUT / "oracle_mechanisms.csv", index=False)

counts = one_seis[0].n_acceptable
mechanisms = dict(events=len(polar.events), solved={trials: {name: sorted({len(x) for x in runs_})
                                                            for name, runs_ in programs.items()}
                                                   for trials, programs in hash_runs.items()},
                  acceptable=dict(
    note="acceptable mechanisms of each event with one trial (seis, seed 0); HASH keeps a random 500 of more",
    events=len(counts), above_500=int((counts > 500).sum()), min=int(counts.min()), median=float(counts.median()),
    max=int(counts.max())))
for trials, programs in hash_runs.items():
    mechanisms[trials] = {name: monte_carlo(programs[name], programs["original"])
                          for name in ("seis", LEGACY)}
mechanisms["30 trials"][AT_SEA_LEVEL] = monte_carlo(at_sea_level, mc_oracle)

# The study's mechanism results (scripts/03_compare.py) from each realization of each program: the
# mainshock's rotation from SCSN's 130/55/165, its grade and polarities; the median rotation of the
# six other SCSN B and C events and of the SCSN D events, each from its SCSN mechanism.
compared = pd.read_csv(OUT / "comparison.csv", index_col=0)
MAIN = 15481673
scsn = compared.dropna(subset=["event_id", "grade"]).set_index("event_id")[["strike", "dip", "rake", "grade"]]
main_id = compared.at[MAIN, "event_id"]


def study_metrics(pref):
    m = rotations(pref, scsn.rename(columns=dict(strike="strike_1", dip="dip_1", rake="rake_1"))).rename(
        columns=dict(rotation="angle"))
    bc = m[(m.index != main_id) & m.grade.isin(["B", "C"])].angle
    d = m[m.grade == "D"].angle
    main = pref.loc[main_id] if main_id in pref.index else None
    return dict(main_angle=float(m.angle.get(main_id, np.nan)), main_grade=None if main is None else main.quality,
                main_polarities=None if main is None else int(main.station_polarity_count),
                bc=len(bc), bc_median=float(bc.median()), d=len(d), d_median=float(d.median()))


realizations = {name: [study_metrics(x) for x in runs_] for name, runs_ in
                (("seis", mc_seis), (LEGACY, mc_legacy), ("original", mc_oracle))}
metrics_now = json.loads((OUT / "metrics.json").read_text())
assert np.isclose(realizations["seis"][0]["bc_median"], compared[(compared.index != MAIN)
                  & compared.grade.isin(["B", "C"])].angle.dropna().median(), rtol=0, atol=1e-9)
assert np.isclose(realizations["seis"][0]["d_median"], metrics_now["d_median"], rtol=0, atol=1e-9)
assert np.isclose(realizations["seis"][0]["main_angle"], compared.at[MAIN, "angle"], rtol=0, atol=1e-9)
study = {}
for name, r in realizations.items():
    study[name] = dict(realizations=r, main_grades=sorted({x["main_grade"] for x in r}),
                       main_within_45=sum(x["main_angle"] <= 45 for x in r),
                       bc_within_45=sum(x["bc_median"] <= 45 for x in r), of=len(r))
    for k in ("main_angle", "bc_median", "d_median"):
        values = np.array([x[k] for x in r])
        study[name][k] = dict(min=float(values.min()), q25=float(np.percentile(values, 25)),
                              median=float(np.median(values)), q75=float(np.percentile(values, 75)),
                              max=float(values.max()))
for name in ("seis", LEGACY):
    study[f"{name} against the original"] = {
        k: dict(mann_whitney_p=float(scipy_stats.mannwhitneyu([x[k] for x in realizations[name]],
                                                              [x[k] for x in realizations["original"]]).pvalue),
                ks_p=float(scipy_stats.ks_2samp([x[k] for x in realizations[name]],
                                                [x[k] for x in realizations["original"]]).pvalue))
        for k in ("main_angle", "bc_median", "d_median")}
study["the study's run"] = dict(realizations["seis"][0], rank_of_main_angle_among_seis=int(
    sum(x["main_angle"] < realizations["seis"][0]["main_angle"] for x in realizations["seis"])) + 1)
mechanisms["study"] = study


def limits_met(trials, name):
    return mechanisms[trials][name]["limits_met"] == mechanisms[trials][name]["of"]


# The verdict is that of the study's 30 trials; one trial (only HASH's random 500 of the acceptable
# mechanisms) is an experiment.
mechanisms["verdict"] = (
    "agrees within random variation" if limits_met("30 trials", "seis") else
    "differs: documented deviation (seis-hash PORTING.md deviations 1 to 3 and 29: with hash.legacy, which reverts "
    "them together, every criterion of its Monte-Carlo test is met)" if limits_met("30 trials", LEGACY) else
    "differs: not explained")
mechanisms["seis_one_trial_limits"] = "seis's tests/oracle_tests/test_hash.py::test_single_trial_matches " \
    "(the same counts and grades, median rotation below 0.02 degrees) holds for events with at most 500 " \
    "acceptable mechanisms, where one trial is deterministic; here every event has more"

save("oracle_catalog", dict(association=association, location=location, relocation=relocation,
                            mechanisms=mechanisms,
                            settings=dict(octo=options, growclust=GROW, hash=YHS)))
print(json.dumps(dict(association=association, location=location), indent=1, default=str)[:8000])
