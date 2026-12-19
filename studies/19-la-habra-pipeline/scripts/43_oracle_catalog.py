# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the catalog stages, each on seis's own output from the stage before
(scripts/02_catalog.py), through the reference wrappers seis's oracle tests use:

1. Association: PyOcto 0.2.2 on the stations, picks, travel-time table and settings that seis's
   `octo.associate` passes to its core (scripts/chain_oracle.py, `Octo`): the front end (projection,
   seis's eikonal table of the model, defaults) is seis's, the search PyOcto's. seis again with
   `legacy_pyocto=True`, which undoes its deviations 1 and 2 (seis-octo PORTING.md).
2. Location: Hypoinverse 1.41 (hyp2000) through seis.test.reference.hypoinverse on seis's Octo events,
   compared as seis's oracle test compares (chain_oracle.compare_locations) on every input as
   Hypoinverse read it (the wrapper's files: picks to 0.01 s, trials to 0.01 minute, 0.01 km and 0.01 s,
   the model to 0.01 km/s; the verdict), and beside it the study's own catalog and the card times
   alone. The model has 61 layers and the original holds 20, so it is hyp2000 rebuilt with NLYR=64
   (scripts/41_build_hyp2000.sh), checked against the unchanged build on the model's top 20 layers.
   At the wrapper's rounding some adjacent layers have equal velocities, so both run once more on CRH
   files without such ties (the ties merged, as seis's read_crh merges them, and the velocities to
   0.001 km/s); and on each set of files the original against itself, from trials moved by one unit
   of their print and restarted from its own solutions (as studies/14 does).
3. Relocation: GrowClust (the original Fortran 90) through seis.test.reference.growclust on seis's
   located catalog and seis's differential times, written in full (the wrapper prints the
   differential times and coefficients to 5 and 4 decimals, the origin times to 0.1 ms and the
   positions to 1e-6 degrees and 0.1 m; as it prints them, an experiment). Then the two causes of
   differences seis's GrowClust PORTING.md gives, removed one at a time and together: the original
   in double precision (scripts/42_build_growclust_f64.sh) and seis given the original's rounded
   interpolated model.
4. Mechanisms: HASH v1.2 (hash_seis, seis's reference build) through seis.test.reference.hash on
   seis's polarities, its input written in full. Every event has more than the 500 acceptable
   mechanisms HASH keeps, so even one trial draws a random sample, and the study's 30 trials random
   depths, each program with its own random numbers: 40 runs of each (seis's seeds 0 to 39; the
   original with the events in 40 orders), compared by the eight criteria of seis-hash's own
   Monte-Carlo test (crates/seis-hash/tests/diff_mc.rs), against the original's own spread.

Writes results/oracle_catalog.json and the per-item tables oracle_octo_events.csv,
oracle_locations.csv, oracle_location_files.csv, oracle_arrivals.csv, oracle_growclust.csv,
oracle_hash.csv, and the originals' results in the study's formats for
scripts/45_oracle_acceptance.py: oracle_hypo.csv, oracle_grow.csv, oracle_mechanisms.csv.
"""

from contextlib import nullcontext
from pathlib import Path
from unittest import mock
import hashlib
import inspect
import json
import os
import re
import shutil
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
from seis.core import to_obspy, velocity
from seis.core import tables as T
from seis.core.tables import EventTables
import seis.associate.octo as octo
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
import seis.io as sio
import seis.waveform as wf
from seis.test.reference import growclust as ref_grow
from seis.test.reference import hash as ref_hash
from seis.test.reference.growclust import core as ref_grow_core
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
    return T.to_tables(cat).origins.query("preferred")[["event_id", "time", "latitude", "longitude", "depth", "method_id",
                                           "cluster_size"]].to_csv(index=False)


# --- seis, as scripts/02_catalog.py ran it ------------------------------------------------------
inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(z, vp, vp / 1.73)
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str}, parse_dates=["time"],
                    usecols=["resource_id", "network", "station", "location", "channel", "phase_hint", "time"])
options = dict(zlim=(0.0, 25000.0), n_picks=8, n_p_picks=4, n_s_picks=2, n_p_and_s_picks=2)
work = Path(tempfile.mkdtemp(prefix="seis-octo-"))  # PyOcto's table files
recorder = co.Octo(work)
with recorder.record():
    events = octo.associate(picks, inv, model, **options)
assert origins_csv(events) == (OUT / "octo.csv").read_text()
assert events.picks[["event_id", "resource_id", "station", "phase_hint", "time"]].to_csv(index=False) == (
    OUT / "assignments.csv").read_text()
TRIAL = 6000.0
located = hypo.locate(events, inv, model, trial_depth=TRIAL)
assert origins_csv(located) == (OUT / "hypo.csv").read_text()
st = seis.read(DATA / "waveforms.mseed")
windows = []
for event in core.to_catalog(located):
    for phase in ("P", "S"):
        windows.extend(wf.trim_to(st, event, phase=phase, pre=2.0, post=3.0))
filtered = seis.Stream(windows).filter("bandpass", freqmin=2.0, freqmax=12.0, zerophase=True)
ct = locate.catalog_differential_times(located).assign(cc=0.0)
cc = wf.correlation_differential_times(located, filtered, pre=0.25, post=0.75, max_lag=0.2)
strong = cc[cc.cc >= 0.6]
times = pd.concat([ct, strong])
GROW = dict(min_cc=0.6, min_good=3)
relocated = grow.relocate(located, inv, model, differential_times=times, seed=1, **GROW)
assert origins_csv(relocated) == (OUT / "grow.csv").read_text()
del windows, filtered
polar = pick.polarity(st.select(component="Z"), located, pick_uncertainty=0.02, pick_offset=0.0)
assert polar.picks[["event_id", "station", "time", "phase_hint", "polarity"]].to_csv(index=False) == (
    OUT / "polarity.csv").read_text()
YHS = dict(bad_fraction=0.05, max_distance=120000.0, max_takeoff_gap=90, max_azimuthal_gap=360, n_trials=30,
           grid_spacing=5.0, cutoff_angle=45.0, min_multiple_probability=0.1, sp_noise=0.3, min_observations=5)
solutions = hash.focal_mechanisms(polar, inv, model, **YHS)
MECH = ["event_id", "strike_1", "dip_1", "rake_1", "quality", "misfit", "station_polarity_count"]
assert solutions.focal_mechanisms.query("preferred")[MECH].to_csv(index=False) == (OUT / "hash.csv").read_text()
del st


# --- 1. Association: PyOcto 0.2.2 on seis's picks -----------------------------------------------
oracle_octo = co.Octo(work)
with oracle_octo.pyocto():
    oracle_events = octo.associate(picks, inv, model, **options)
legacy_octo = co.Octo(work)
with legacy_octo.record():
    octo.associate(picks, inv, model, legacy_pyocto=True, **options)
assert len(recorder.calls) == len(oracle_octo.calls) == len(legacy_octo.calls) == 1
mine_out, theirs_out = recorder.calls[0]["out"], oracle_octo.calls[0]["out"]
association = dict(default=co.compare_octo(mine_out, theirs_out),
                   legacy_pyocto=co.compare_octo(legacy_octo.calls[0]["out"], theirs_out),
                   stations=len(recorder.calls[0]["ids"]), picks=len(picks),
                   time_before=float(recorder.calls[0]["kwargs"]["time_before"]))
# seis-octo PORTING.md, "Differential tests and tolerances": default mode, the number of events within
# 1 %, at least 95 % of them with the same picks, and those within 1e-6 s and 1e-6 km; legacy mode
# bit-identical.
for mode, x in association.items():
    if not isinstance(x, dict):
        continue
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
co.octo_events(theirs_out).assign(picks=lambda d: d.picks.map(sorted)).to_csv(OUT / "oracle_octo_events.csv",
                                                                                index=False)


# --- 2. Location: Hypoinverse 1.41, rebuilt for 61 layers ---------------------------------------
wrapper = sys.modules[co.ref_hypo.locate.__module__]  # where the wrapper looks up write_crh
WRITE_CRH = wrapper.write_crh


def crh_three_decimals(path, velocity_model, wave="P"):
    """The wrapper's CRH file with the velocities to 0.001 km/s: F5.2 reads an explicit decimal
    point, and a velocity below 10 km/s fits its five columns with three decimals."""
    WRITE_CRH(path, velocity_model, wave)
    vel = hypo_formats.km_model(velocity_model)["vp" if wave.upper() == "P" else "vs"].values
    head, *layers = Path(path).read_text().splitlines()
    assert len(layers) == len(vel) and (vel < 10).all()
    Path(path).write_text("\n".join([head, *(f"{v:5.3f}{x[5:]}" for v, x in zip(vel, layers))]) + "\n")


def hyp2000(catalog, build="nlyr64", velocity_model=None, workdir=None, crh=None, **settings):
    """The reference wrapper with `build`'s hyp2000 first on its path, the wrapper's 20-layer check
    raised to 64 for that build, and `crh` (if given) writing the CRH files."""
    folder = HYP2000 / build
    saved = os.environ.get("SEIS_BIN_DIR", ""), hypo_formats.MAX_CRH_LAYERS
    os.environ["SEIS_BIN_DIR"] = os.pathsep.join([str(folder), saved[0]])
    hypo_formats.MAX_CRH_LAYERS = 64 if build == "nlyr64" else 20
    wrapper.write_crh = crh or WRITE_CRH
    try:
        assert program_path("hyp2000").resolve().parent == folder.resolve()
        return co.hypoinverse(catalog, inv, model if velocity_model is None else velocity_model,
                              trial_depth=TRIAL, workdir=workdir, **settings)
    finally:
        os.environ["SEIS_BIN_DIR"], hypo_formats.MAX_CRH_LAYERS = saved
        wrapper.write_crh = WRITE_CRH


def crh_ties_merged(path, velocity_model, wave="P"):
    """The wrapper's CRH file (velocities to 0.01 km/s) without the layers whose velocity, so
    rounded, equals the one above: the model seis's read_crh makes of the wrapper's file."""
    WRITE_CRH(path, velocity_model, wave)
    head, *layers = Path(path).read_text().splitlines()
    kept = [x for k, x in enumerate(layers) if k == 0 or x[:5] != layers[k - 1][:5]]
    Path(path).write_text("\n".join([head, *kept]) + "\n")


def print_file(wd):
    """From hyp2000's print file, by event row: the iteration it stopped at (ITR, under its NSTA NPHS
    heading) and the model depths (km, to 0.01) of all its iterations (studies/14's reader)."""
    lines = (Path(wd) / "seis.prt").read_text().splitlines()
    iteration = re.compile(r"^\s*(\d+)\s+-?[\d.]+\s+(\d+)\s+([\d.]+)\s+(\d+)W\s*([\d.]+)\s+(-?[\d.]+)\s")
    stop, depths, event = {}, {}, None
    for i, line in enumerate(lines):
        m = re.search(r"SEQUENCE NO\.\s+\d+, ID NO\.\s+(\d+)", line)
        if m:
            event = int(m[1]) - 1
            continue
        m = iteration.match(line)
        if m and event is not None:
            depths.setdefault(event, []).append(float(m[6]))
        if line.startswith(" NSTA NPHS") and event is not None:
            stop[event] = int(lines[i + 1].split()[5])
            event = None
    return stop, depths


def visits(depths, bands):
    """Whether any of the printed depths (km) lies in one of the layers (top, next top): HYTRH puts
    a source in the layer whose top is the last at or above it."""
    return any(a <= z < b for z in depths for a, b in bands)


def ties(path):
    """The CRH layers (model depths of the two tops, km) whose velocity equals the next layer's.
    hyp2000's HYTRH divides by the square root of the difference of their squared velocities, so
    for a source in such a layer its crossover distance is NaN and it never tries the direct ray;
    seis's read_crh merges the two layers into one."""
    layers = [x for x in Path(path).read_text().splitlines()[1:] if x.strip()]
    return [(float(a[5:10]), float(b[5:10])) for a, b in zip(layers, layers[1:]) if float(a[:5]) == float(b[:5])]


def commands(wd):
    """ZTR, MIN and ERR of the wrapper's command file."""
    text = (Path(wd) / "seis.hyp").read_text()
    ztr = re.search(r"^ZTR (\S+) F$", text, re.M)
    return dict(trial_depth=float(ztr[1]) * 1000, min_stations=int(re.search(r"^MIN (\d+)$", text, re.M)[1]),
                reading_error=float(re.search(r"^ERR (\S+)$", text, re.M)[1]))


def ended_at(wd, stops, legacy):
    """Thresholds of seis's stop test that end its iterations where hyp2000's ended (`stops`, by event
    row), with the files in `wd`: the RMS change (`min_rms_change`) or the step (`min_adjustment`) below
    which it stops; the iterations before the stop do not depend on them. The first of those tried for
    each event; an event that none ends there is left out."""
    read, found = co.file_inputs(wd), {}
    for change, step in [*((c, 1e-6) for c in np.geomspace(1e-8, 1.0, 161)),
                         *((1e-12, s) for s in np.geomspace(1e-2, 1e5, 141))]:
        thresholds = dict(min_rms_change=float(change), min_adjustment=float(step))
        n = hypo.locate_arrays(**read, legacy_hypoinverse141=legacy, **commands(wd), **thresholds)["iterations"]
        found.update({k: thresholds for k in stops if k not in found and n[k] == stops[k]})
        if len(found) == len(stops):
            break
    return found


catalog = core.to_catalog(events)
assert origins_csv(hypo.locate(catalog, inv, model, trial_depth=TRIAL)) == (OUT / "hypo.csv").read_text()
MODES = {"default": {}, "legacy": dict(legacy_hypoinverse141=True)}
FILES = {"the wrapper's, 0.01 km/s": None, "ties merged": crh_ties_merged, "velocities to 0.001 km/s": crh_three_decimals}
hyp2000_files = {name: Path(tempfile.mkdtemp(prefix="seis-hyp2000-")) for name in FILES}
originals = {name: hyp2000(catalog, workdir=hyp2000_files[name], crh=writer) for name, writer in FILES.items()}
stock = next(iter(FILES))  # the original's run: the wrapper's files as it writes them
oracle_located = originals[stock]
trial_commands = commands(hyp2000_files[stock])
# The verdict is that of seis on every input as Hypoinverse read it: the pick times, the trial origins,
# the stations and the model of the wrapper's files (chain_oracle.locate_on_files), the only runs in
# which both programs have the same input. Beside it the study's own catalog (seis's inputs in full:
# how far the published locations are from the original's), and the card times alone, an experiment.
cards = co.on_cards(catalog)
moved = [abs(a.time - b.time) for e, f in zip(catalog, cards) for a, b in zip(e.picks, f.picks)]
EVERY = "every input as Hypoinverse read it"
runs = {("seis's own inputs", "default"): hypo.locate(catalog, inv, model, trial_depth=TRIAL)}
for mode, kw in MODES.items():
    runs["the card times", mode] = hypo.locate(cards, inv, model, trial_depth=TRIAL, **kw)
    runs[EVERY, mode] = co.locate_on_files(catalog, inv, model, hyp2000_files[stock], trial_depth=TRIAL, **kw)[0]
location, per_event, arrivals = dict(events=len(catalog)), [], []
for (inputs, mode), result in runs.items():
    rows, location[f"{inputs}, {mode}"] = co.compare_locations(result, oracle_located, legacy=mode == "legacy")
    per_event.append(rows.assign(inputs=inputs, mode=mode))
    if inputs != "the card times":
        arrivals.append(co.arrivals_table(result, oracle_located).assign(inputs=inputs, mode=mode))
location["seis's own inputs, default"].update(
    verdict="none: not the original's input (its phase cards hold 0.01 s, and its trials and model are rounded)")


# What separates the two. The study's model has no equal velocities in adjacent layers, but seis's
# reference wrapper writes the CRH files to 0.01 km/s at this seis commit (F5.2 reads an explicit
# decimal point, so three decimals fit, and since seis#57, 31a10004, it writes them), which makes some
# equal (ties()). A source in the upper of two such layers never gets hyp2000's direct ray; seis's
# read_crh merges them (seis-hypoinverse PORTING.md at 31a10004, "Adjacent layers of equal velocity are
# merged"). So both programs run once more on CRH files without ties: the ties merged (the model
# seis's read_crh makes of the wrapper's files), and the velocities to 0.001 km/s. On each set of
# files: seis (default and legacy) against the original; then, for the events still outside that end at
# another iteration, seis ended at the original's (`ended_at`), which shows what is left when both stop
# at the same one, not why they stop elsewhere; and the original against itself, from trials moved by
# one unit of their print (0.01 minute, which the wrapper writes exactly) and restarted from its own
# solutions.
def started_at(solution=None, north=0, east=0):
    """The Octo events with their trial origins replaced by those of `solution`, a located catalog, or
    moved by whole units of 0.01 minute."""
    o = events.origins.copy()
    assert o.event_id.tolist() == events.events.event_id.tolist()  # one origin per event, in row order
    if solution is not None:
        own = [e.preferred_origin() for e in solution]
        o["time"] = pd.to_datetime([x.time.ns for x in own]).astype(o["time"].dtype)
        for k in ("latitude", "longitude", "depth"):
            o[k] = [getattr(x, k) for x in own]
    o["latitude"] += north / 6000
    o["longitude"] += east / 6000
    return core.to_catalog(EventTables(**{**events.as_dict(), "origins": o}))


VARIANTS = {f"trial {name}": dict(north=n, east=e) for name, n, e in
            (("0.01' north", 1, 0), ("0.01' south", -1, 0), ("0.01' east", 0, 1), ("0.01' west", 0, -1))}
SPREAD = ["horizontal", "depth", "time"]
location["ties"] = dict(
    note="CRH layers (top, next top, km below the model top) whose velocity at 0.01 km/s equals the next layer's, "
         "in the files of seis's reference wrapper; in_full: pairs equal in the study's model itself",
    **{wave: ties(hyp2000_files[stock] / f"seis_{wave}.crh") for wave in "ps"},
    in_full={wave: int((np.diff(model["v" + wave].values) == 0).sum()) for wave in "ps"})
assert not any(location["ties"]["in_full"].values())
file_rows, within = [], {}
for files_name, writer in FILES.items():
    wd, theirs = hyp2000_files[files_name], originals[files_name]
    left = {wave: ties(wd / f"seis_{wave}.crh") for wave in "ps"}
    assert bool(left["p"] or left["s"]) == (writer is None)
    stops, depths = print_file(wd)
    assert sorted(stops) == list(range(len(catalog)))
    stops = np.array([stops[k] for k in range(len(catalog))])
    # only the files with ties have layers without a direct ray
    visited = np.array([visits(depths[k], left["p"] + left["s"]) for k in range(len(catalog))])
    spread, itself = [], {}
    for vname, kw in [*VARIANTS.items(), ("restart from its own solution", dict(solution=theirs))]:
        with tempfile.TemporaryDirectory() as again:
            rows, s = co.compare_locations(hyp2000(started_at(**kw), workdir=again, crh=writer), theirs, legacy=True)
        itself[vname] = {k: s[k] for k in ("events_within", "origins_within", "largest", "median")}
        spread.append(rows[SPREAD])
    spread = pd.concat(spread).groupby(level=0).max()  # per event and coordinate, the largest of the five
    summary = {"equal adjacent velocities": left, "the original against itself": itself,
               "largest change of the original": {k: float(spread[k].max()) for k in SPREAD}}
    if writer is None:
        summary["original's iterations reaching a tie"] = int(visited.sum())
    for mode, kw in MODES.items():
        mine, iterations = co.locate_on_files(catalog, inv, model, wd, trial_depth=TRIAL, **kw)
        rows, s = co.compare_locations(mine, theirs, legacy=mode == "legacy")
        outside, other_stop = ~rows.within.to_numpy(), np.array(iterations) != stops
        # ended at the original's iteration, the events outside that stop elsewhere
        wanted = {int(k): int(stops[k]) for k in np.flatnonzero(outside & other_stop)}
        found = ended_at(wd, wanted, mode == "legacy")
        there = list(mine)
        for thresholds in {tuple(x.items()) for x in found.values()}:
            again = co.locate_on_files(catalog, inv, model, wd, trial_depth=TRIAL, **kw, **dict(thresholds))[0]
            for k, x in found.items():
                if tuple(x.items()) == thresholds:
                    there[k] = again[k]
        rows_there, s_there = co.compare_locations(there, theirs, legacy=mode == "legacy")
        still = ~rows_there.within.to_numpy()
        reached = np.isin(np.arange(len(rows)), list(found))
        # the solution compared last, against how far the original itself moved, coordinate by coordinate
        own = np.logical_and.reduce([(rows_there[k] <= spread[k] + 1e-9).to_numpy() for k in SPREAD])
        s.update(
            same_stop_iteration=int((~other_stop).sum()), outside_with_another_stop=len(wanted),
            ended_at_the_originals_iteration=dict(
                note="the events outside that stop elsewhere, ended at the original's iteration by the first of the "
                     "thresholds tried that does; the others as they are",
                reached=len(found), not_reached=len(wanted) - len(found),
                within_then=int((outside & ~still).sum()), still_outside=int(still.sum()),
                still_outside_not_reached=int((still & other_stop & ~reached).sum()),
                still_outside_origins=int((~rows_there.origin_within).sum()),
                still_outside_within_the_originals_spread=int((still & own).sum()),
                still_outside_largest={k: float(rows_there[k][still].max()) if still.any() else 0.0 for k in co.ORIGIN},
                **{k: s_there[k] for k in ("events_within", "origins_within", "events_beyond", "flips", "verdict")}))
        if writer is None:
            s.update(outside_visiting_a_tie=int((visited & outside).sum()),
                     within_visiting_a_tie=int((visited & ~outside).sum()))
        summary[mode] = s
        within[files_name, mode] = ~outside
        within[files_name, mode, "ended"] = ~still
        file_rows.append(rows.assign(
            files=files_name, mode=mode, iterations=iterations, oracle_iterations=stops,
            visited_a_tie=visited if writer is None else pd.NA, ended_at_the_originals=reached,
            **{f"{k}_there": rows_there[k] for k in (*co.ORIGIN, "within", "origin_within", "failed")},
            **{f"oracle_spread_{k}": spread[k] for k in SPREAD}, there_within_the_originals_spread=own)
            .reset_index(names="row"))
    location.setdefault("files", {})[files_name] = summary
pd.concat(file_rows).to_csv(OUT / "oracle_location_files.csv", index=False)
# From the verdict's runs on, one thing at a time, how many events are within every tolerance of the oracle
# test, and how many a step brings within them and takes out: the counts are not nested. The last step is an
# experiment on the events left, not a cause. seis's own inputs and the card times come before, on other
# inputs than the original's.
fine = "velocities to 0.001 km/s"
own_within = {name: rows.within.to_numpy() for name, rows in zip(runs, per_event)}
assert (own_within[EVERY, "default"] == within[stock, "default"]).all()
location["steps"], before = [], None
for step, now in (("the study's run, seis's own inputs", own_within["seis's own inputs", "default"]),
                  ("the card times", own_within["the card times", "default"]),
                  ("every input as Hypoinverse read it, the wrapper's files: the verdict", within[stock, "default"]),
                  ("the same, the equal layers merged for Hypoinverse too", within["ties merged", "default"]),
                  ("the model to 0.001 km/s for both instead, no equal layers", within[fine, "default"]),
                  ("and legacy_hypoinverse141=True", within[fine, "legacy"]),
                  ("and, if outside, ended at the original's iteration", within[fine, "legacy", "ended"])):
    location["steps"].append(dict(step=step, events_within=int(now.sum()), **(
        {} if before is None else dict(brought_within=int((now & ~before).sum()), taken_out=int((before & ~now).sum())))))
    before = now
last = location["files"][fine]["legacy"]["ended_at_the_originals_iteration"]
every = location[f"{EVERY}, default"]
location["verdict"] = (
    every["verdict"] if not every["verdict"].startswith("differs") else
    "differs: documented deviation (seis-hypoinverse PORTING.md at 31a10004: the merged layers of equal velocity and "
    "the deviations legacy mode reverts)" if location["files"][fine]["legacy"]["verdict"] == "agrees within tolerance" else
    f"differs: not explained ({every['events'] - every['events_within']} of {every['events']} events beyond the oracle "
    f"test's tolerances on every input as Hypoinverse read it; without equal layers and in legacy mode "
    f"{every['events'] - location['files'][fine]['legacy']['events_within']}, of which {last['still_outside']} even when "
    "ended at the original's iteration where a threshold tried does that)")
# The original itself, on the wrapper's files against those to 0.001 km/s: what the ties change in it.
location["hyp2000, 0.01 against 0.001 km/s"] = co.compare_locations(oracle_located, originals[fine], legacy=True)[1]
# The rebuild changes nothing else: on the model's top 20 layers, the unchanged build (as seis's
# scripts/build_reference.sh builds it and as 41_ builds it) and the NLYR=64 build write the same archive.
top20 = model.isel(depth=slice(0, 20))
arcs = {}
for build in ("reference", "nlyr20", "nlyr64"):
    with tempfile.TemporaryDirectory() as wd:
        if build == "reference":
            saved = hypo_formats.MAX_CRH_LAYERS
            co.hypoinverse(catalog, inv, top20, trial_depth=TRIAL, workdir=wd)
            assert hypo_formats.MAX_CRH_LAYERS == saved
        else:
            hyp2000(catalog, build=build, velocity_model=top20, workdir=wd)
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
location.update(trial=trial_commands, picks_moved_to_card_times=int(sum(m > 0 for m in moved)), picks=len(moved),
                largest_move=float(max(moved)))
for folder in hyp2000_files.values():
    shutil.rmtree(folder)
pd.concat(per_event).to_csv(OUT / "oracle_locations.csv", index=False)
pd.concat(arrivals).to_csv(OUT / "oracle_arrivals.csv", index=False)
# The original's origins in the form of the study's hypo.csv, for scripts/45_oracle_acceptance.py.
oracle_origins = T.to_tables(oracle_located).origins.query("preferred")
assert oracle_origins.event_id.is_unique and set(oracle_origins.event_id) == set(events.events.event_id)
oracle_origins[["event_id", "time", "latitude", "longitude", "depth", "method_id"]].to_csv(OUT / "oracle_hypo.csv",
                                                                                            index=False)


# --- 3. Relocation: GrowClust on seis's located catalog and differential times ------------------
# The wrapper prints the differential times to 5 decimals and the coefficients to 4 in xcordata.txt,
# the origin times to 0.1 ms, the event positions to 1e-6 degrees and 0.1 m in evlist.txt and the
# station positions to 1e-6 degrees in stlist.txt, where seis uses them all in full. The oracle gets
# them in full (%.17g): the wrapper's own writer with those formats changed, in memory (as
# studies/16-magna-relocation does for the times). The station elevations stay at the wrapper's
# 0.1 m, from which it computes the datum it writes the model at.
FULL_FORMATS = (("{row.dt:.5f}", "{row.dt:.17g}"), ("{row.rxcor:.4f}", "{row.rxcor:.17g}"), ("{sec:.4f}", "{sec:.17g}"),
                ("{origin.latitude:.6f} {origin.longitude:.6f} {depth:.4f}",
                 "{origin.latitude:.17g} {origin.longitude:.17g} {depth:.17g}"),
                ("{row.latitude:.6f} {row.longitude:.6f}", "{row.latitude:.17g} {row.longitude:.17g}"))
_source = inspect.getsource(ref_grow_core.write_inputs)
for _printed, _full in FULL_FORMATS:
    assert _source.count(_printed) == 1, f"the wrapper's format {_printed}"
    _source = _source.replace(_printed, _full)
_namespace = dict(ref_grow_core.__dict__)
exec(compile(_source, "write_inputs_full_precision", "exec"), _namespace)
WRAPPER_WRITE, FULL_WRITE = ref_grow_core.write_inputs, _namespace["write_inputs"]
objects = to_obspy(located)


def growclust(full=True, program=None):
    """The original GrowClust through the wrapper: the study's settings, the inputs in full or as the
    wrapper prints them, and `program` (default: seis's reference build) as its growclust. Per event
    its position and whether it moved (a cluster of two or more); and the interpolated model the
    program wrote (vzfine.txt) with the datum it measures depths from (m above sea level)."""
    saved = os.environ.get("SEIS_BIN_DIR", "")
    ref_grow_core.write_inputs = FULL_WRITE if full else WRAPPER_WRITE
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
        ref_grow_core.write_inputs = WRAPPER_WRITE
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
    rounded = sio.read_velocity_model(Path(wd) / "vzfine.txt", format="growclust.vzmodel", datum=datum,
                                      vpvs_factor=1.73)
seis_rounded = seis_growclust(grow.relocate(located, inv, rounded, differential_times=times, seed=1, **GROW))
mine_grow = seis_growclust(relocated)
printed_grow = growclust(full=False)[0]
printed_f64_grow = growclust(full=False, program=GROWCLUST_F64)[0]
pairs = {"original": (mine_grow, original_grow),
         "original in double precision": (mine_grow, f64_grow),
         "original, seis given its rounded model": (seis_rounded, original_grow),
         "original in double precision, seis given its rounded model": (seis_rounded, f64_grow),
         "original, inputs as printed": (mine_grow, printed_grow),
         "original against itself, inputs as printed": (original_grow, printed_grow),
         "original in double precision against itself, inputs as printed": (f64_grow, printed_f64_grow)}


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
# it draws from two streams that run through the whole input: RAN_NORM for the depths of the trials (30 trials:
# 29 draws for each event, before its polarities are counted), and `rand(0)` for the 500 mechanisms kept.
# Order 0 is the study's, the others are seeded random permutations. Seed 0 is the study's run.
REALIZATIONS = 40
ONE_TRIAL = 20
COLUMNS = ["strike_1", "dip_1", "rake_1", "quality", "probability", "n_acceptable", "station_polarity_count",
           "misfit"]
SDR = ["strike_1", "dip_1", "rake_1"]
# The wrapper prints HASH's input to 1e-6 degrees, 0.1 m and 0.001 degrees, where seis uses it in full. HASH
# reads its driver's file list-directed (`read (12,*)`), so it can hold every digit: the wrapper's own
# writer with those formats changed, in memory, as for GrowClust. (HASH keeps single precision.)
ref_hash_core, hash_core = (sys.modules[x.focal_mechanisms.__module__] for x in (ref_hash, hash))
HASH_FORMATS = (("{ev.latitude:.6f} {ev.longitude:.6f}", "{ev.latitude:.17g} {ev.longitude:.17g}"),
                ("{(ev.depth - top) / 1000.0:.4f} {ev.horizontal_error / 1000.0:.4f}",
                 "{(ev.depth - top) / 1000.0:.17g} {ev.horizontal_error / 1000.0:.17g}"),
                ("{sez / 1000.0:.4f}", "{sez / 1000.0:.17g}"),
                ("{ob.azimuth:.3f} {the:.3f} {azimuth_uncertainty:.3f}",
                 "{ob.azimuth:.17g} {the:.17g} {azimuth_uncertainty:.17g}"),
                ("{ob.takeoff_sigma:.3f} {ob.distance / 1000.0:.4f}", "{ob.takeoff_sigma:.17g} {ob.distance / 1000.0:.17g}"),
                ("{ob.log_sp:.5f}", "{ob.log_sp:.17g}"))
_source = inspect.getsource(ref_hash_core.write_input)
for _printed, _full in HASH_FORMATS:
    assert _source.count(_printed) == 1, f"the wrapper's format {_printed}"
    _source = _source.replace(_printed, _full)
_namespace = dict(ref_hash_core.__dict__)
exec(compile(_source, "write_input_full_precision", "exec"), _namespace)


def solve(module, cat, **kw):
    """Each solved event's preferred mechanism from `module`'s focal_mechanisms (seis's or the
    reference wrapper's, with the input in full), with the mean of its two plane uncertainties, which
    neither catalog keeps: both build their rows with `mechanism_rows`, where they are recorded."""
    recorded, rows = [], module.mechanism_rows

    def mechanism_rows(inputs, solutions):
        first = solutions[solutions.solution == 1]
        recorded.append(pd.Series(
            first[["fault_plane_uncertainty", "aux_plane_uncertainty"]].to_numpy(float).mean(axis=1),
            index=inputs.events.event_id.to_numpy()[first.event.to_numpy()], name="plane_uncertainty"))
        return rows(inputs, solutions)

    with mock.patch.object(module, "mechanism_rows", mechanism_rows), (
            mock.patch.object(module, "write_input", _namespace["write_input"]) if module is ref_hash_core
            else nullcontext()):
        result = module.focal_mechanisms(cat, inv, model, **kw)
    table = result.focal_mechanisms.query("preferred").set_index("event_id")[COLUMNS]
    (uncertainty,) = recorded
    assert table.index.is_unique and set(table.index) == set(uncertainty.index)
    return table.join(uncertainty)


def reordered(cat, k):
    """The polarity catalog with its events in order `k`: the study's (0), or a seeded random permutation
    (every other table as it is)."""
    tables = cat.as_dict()
    if k:
        order = np.random.default_rng(k).permutation(len(tables["events"]))
        tables["events"] = tables["events"].iloc[order].reset_index(drop=True)
    return EventTables(**tables)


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
        "seis": [solve(hash_core, polar, seed=k, **kw) for k in range(count)],
        "seis, legacy_hash_v12": [solve(hash_core, polar, seed=k, legacy_hash_v12=True, **kw) for k in range(count)],
        "original": [solve(ref_hash_core, reordered(polar, k), **kw) for k in range(count)]}
    for runs_ in hash_runs[trials].values():  # every run drew other numbers
        assert len({x.sort_index().to_csv() for x in runs_}) == count
one_seis = hash_runs["one trial"]["seis"]
mc_seis, mc_legacy, mc_oracle = hash_runs["30 trials"].values()
assert mc_seis[0].reset_index()[MECH].to_csv(index=False) == (OUT / "hash.csv").read_text()  # seed 0: the study's
hash_rows = []
for trials, programs in hash_runs.items():
    for name in ("seis", "seis, legacy_hash_v12"):
        for k, (x, y) in enumerate(zip(programs[name], programs["original"])):
            hash_rows.append(rotations(x, y).assign(run=name.replace("seis", trials), realization=k).reset_index())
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
                          for name in ("seis", "seis, legacy_hash_v12")}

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
                (("seis", mc_seis), ("seis, legacy_hash_v12", mc_legacy), ("original", mc_oracle))}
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
for name in ("seis", "seis, legacy_hash_v12"):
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
    "differs: documented deviation (seis-hash PORTING.md deviations 1 to 3: with legacy_hash_v12, which reverts "
    "them, every criterion of its Monte-Carlo test is met)" if limits_met("30 trials", "seis, legacy_hash_v12") else
    "differs: not explained")
mechanisms["seis_one_trial_limits"] = "seis's tests/oracle_tests/test_hash.py::test_single_trial_matches " \
    "(the same counts and grades, median rotation below 0.02 degrees) holds for events with at most 500 " \
    "acceptable mechanisms, where one trial is deterministic; here every event has more"

save("oracle_catalog", dict(association=association, location=location, relocation=relocation,
                            mechanisms=mechanisms,
                            settings=dict(octo=options, trial_depth=TRIAL, growclust=GROW, hash=YHS)))
print(json.dumps(dict(association=association, location={k: v for k, v in location.items()
                                                         if k not in ("crh_ties",)}), indent=1, default=str)[:8000])
