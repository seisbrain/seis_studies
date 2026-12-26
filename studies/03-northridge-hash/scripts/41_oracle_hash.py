# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: the original HASH v1.2 on the inputs seis received, compared with seis.

The builds (scripts/40_build_hash_drivers.sh, from the HASH sources seis vendors):

- v1.2: HASH v1.2's sources with two of the three include files seis changed put back to v1.2's
  values (takeoff tables 0-39 km deep in 3 km steps and 0-200 km in distance, 500 picks per event;
  rot.inc keeps seis's 2 degrees): HASH's own sample drivers hash_driver1 to hash_driver3 and
  seis's driver hash_seis, at -O3 and -O0;
- seis's: hash_seis with seis's include files (tables 0-100 km deep and 0-300 km in distance, in
  2 km steps), at -O3 from SEIS_BIN_DIR (seis's scripts/build_reference.sh; seis's oracle tests run
  it) and at -O0.

The comparisons:

1. The original as distributed: the v1.2 sample drivers on the story's files (the control files,
   the phase, amplitude and station files, the vz.* profiles), against seis as the study ran it
   and against the bundled outputs.
2. Like for like: hash_seis with seis's tables on what the study gave seis (the observations, the
   models, the settings; in example 1 the measured rays); seis's tables are seis's build's
   (PORTING.md, deviation 11). With one trial example 1 goes to hash_driver1 too.
3. The causes between the two, with one trial (nothing random but the subsets of events with more
   than 500 acceptable mechanisms): the tables, the drivers' reading of the files, a
   channel read twice and the optimisation level. The drivers' reading is replayed: hash_driver2 prints its first trial's rays,
   and a diagnostic copy of hash_driver3 (build/hash/v1.2/O3-rays) its rays and S/P ratios; then the
   drivers' flat-earth geometry, in double precision and in single precision as they compute it, with
   one trial and with 30, and with 30 also without the event 3153955 and with only its geometry in
   double precision, whose pattern is consistent with HASH's shared random stream.

4. The bias of the planes' uncertainties against the drivers, again with those causes taken out: seis
   with v1.2's tables and the drivers' geometry and S/P ratios against the drivers with one reading of
   each channel (section 6c). The rule, fixed before the first such run: a missed limit counts as
   explained if the bias of the same number of realizations then lies within the limit made from them.

The sample drivers' angles are those they print in full on their standard output, and their planes'
uncertainties those of diagnostic copies that print them in full. Against the bundled outputs, and where
fields are compared as printed, both sides are the mechanism files (whole degrees).

The -O0 builds are compared with -O3 and with the bundled outputs, never with seis: at -O0 (seen with
gfortran 15.3 and 16.2 on x86-64) HASH v1.2's FOCALAMP_MC reads a stale step of its S/P tables after its first call and
ignores the S/P ratios of every later event (seis's vendor/README.md).

The 30-trial runs are compared in eight random realizations of each side: the original's single
random stream moved on by reordering the events, seis's seeds 0 to 7.
"""

from pathlib import Path
import ctypes
import ctypes.util
import dataclasses
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from obspy.imaging.beachball import aux_plane
from scipy.optimize import linear_sum_assignment
import seis.io as sio
import seis.source.hash as hash
from seis import source
from seis._seis.hash import TakeoffTable
from seis.core.earth import points
from seis.core.geo import gps2dist_azimuth
from seis.source.hash._catalog import collect
from seis.source.hash.core import SETTINGS, engine, takeoff_table
from seis.test.reference.hash import focal_mechanisms as original
from seis.test.reference.hash.core import _velocity_file, read_output, write_input

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
BUILD = STUDY / "build" / "hash"
root = DATA / "hash"
REALIZATIONS = 8
SHIFTS = [0] + [3 * k for k in range(1, REALIZATIONS)]
RUNS = ("1", "2", "3", "3_open", "2_all", "3_all")
FILE_RUNS = ("1", "2", "3", "2_all", "3_all")  # the drivers have no 3_open: its gaps change nothing (section 2)
V12 = {"O3": BUILD / "v1.2" / "O3", "O0": BUILD / "v1.2" / "O0"}
DIAGNOSTIC = BUILD / "v1.2" / "O3-rays"  # the drivers with more prints
V12_GRID = dict(max_depth=39000.0, depth_spacing=3000.0, max_distance=200000.0, distance_spacing=2000.0)
SENSITIVE = "3153955"  # where the five-model replays start to differ (section 6b); no other event was tried
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hash_seis): seis's scripts/build_reference.sh")
REFERENCE = Path(os.environ["SEIS_BIN_DIR"]) / "hash_seis"  # seis's tables, -O3
SEIS_TABLES_O0 = BUILD / "seis" / "O0" / "hash_seis"
needed = [V12[o] / f"hash_driver{n}" for o in V12 for n in (1, 2, 3)] + [V12["O3"] / "hash_seis", SEIS_TABLES_O0]
needed += [DIAGNOSTIC / f"hash_driver{n}" for n in (1, 2, 3)]
needed += [BUILD / "v1.2-rot5" / "O3" / f"hash_driver{n}" for n in (1, 2, 3)]
needed += [BUILD / "v1.2" / b / "hash_driver3" for b in ("O3-fmamp-O0", "O3-init-zero")]
if not all(f.exists() for f in needed):
    raise SystemExit("build the HASH oracles first: scripts/40_build_hash_drivers.sh")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item()) + "\n")


# --- The inputs, decoded exactly as scripts/01_mechanisms.py decodes them -------------------
controls = [(root / f"example{i}.inp").read_text().splitlines() for i in (1, 2, 3)]
models_all = [s for s in controls[1] if s.startswith("vz.")]
story_models = ["vz.socal"]
options = dict(bad_fraction=.1, settings=dict(dang=5, nmax0=500, cangle=45, prob_max=.25))
rev = hash.io.read_reversals(root / "scsn.reverse")


def read_phases(path, format):
    """The catalog of a phase file, its polarities reversed as scsn.reverse says."""
    cat = sio.read_events(path, format)
    polarity = hash.io.apply_reversals(cat.picks, cat.origins, rev).polarity
    return cat.replace(picks=cat.picks.assign(polarity=polarity))


example1 = read_phases(root / "north1.phase", "hash.fpfit_phase")
# the events whose rays have no errors in the file: HASH takes them as they are, as one trial does
EXACT = example1.arrivals.event_id[example1.arrivals.takeoff_angle_uncertainty.isna()].unique()
cat = read_phases(root / "north2.phase", "hash.scedc_phase")
stations = hash.io.read_stations(root / "scsn.stations")
amp = hash.io.read_amplitudes(root / "north3.amp")
cor = hash.io.read_corrections(root / "north3.statcor")
amp["observed_channel"] = amp.channel
alias = amp.station.isin(["NHL", "GRH", "SMF", "SYL"]) & amp.channel.str.startswith("E")
amp.loc[alias, "channel"] = "V" + amp.loc[alias, "channel"].str[1:]
a = amp[amp.event_id.isin(cat.events.event_id)].merge(cor.drop(columns="network"), on=["station", "channel"], validate="m:1")
a = a[(a.p_amplitude.abs() >= 3 * a.p_noise) & (a.s_amplitude >= 3 * a.s_noise) & (a.p_amplitude != 0)].copy()
a["sp_ratio"] = a.s_amplitude / a.p_amplitude.abs() * 10 ** (-a.correction)
models = {f: sio.read_velocity_model(root / f, "hash.velocity") for f in models_all}


def catalog_inputs(run, n_trials=30):
    """What scripts/01_mechanisms.py gives focal_mechanisms for `run`: the catalog, the stations and
    the models (none for example 1, whose rays come with the picks), and the keywords."""
    if run == "1":
        # the file gives azimuths an error of 1 degree (but for EXACT); one trial takes the rays as they are
        error = dict(sazi=1) if n_trials > 1 else {}
        return example1, None, None, options | dict(
            max_station_distance=120000, settings=options["settings"] | error)
    kwargs = dict(max_station_distance=120000)
    if run[0] == "3":
        kwargs = dict(sp_ratios=a[["event_id", "network", "station", "sp_ratio"]], min_picks=0,
                      max_station_distance=1000000)
    if run == "3_open":
        kwargs.update(max_azimuthal_gap=360, max_takeoff_gap=180)
    return cat, stations, [models[f] for f in model_files(run)], options | kwargs


def model_files(run):
    return models_all if run.endswith("_all") else story_models


def preferred(rows):
    """One row per event: its most probable solution (as the study picks them)."""
    df = pd.DataFrame(rows)
    return df.sort_values("probability", ascending=False, kind="stable").drop_duplicates("event_id")


def from_catalog(catalog):
    fm = catalog.focal_mechanisms

    def noted(text, missing=None):
        """The whole number after `text` in HASH's comment (`missing` where it is not there)."""
        found = fm.comments.astype(str).str.extract(rf"{text} (\d+)")[0]
        assert missing is not None or found.notna().all(), text
        return found.fillna(str(missing)).astype(int)

    return preferred(dict(
        event_id=fm.event_id, grade=fm.quality, n=fm.station_polarity_count, ratios=noted("S/P ratios", 0),
        misfit=fm.misfit, probability=fm.probability, strike=fm.strike_1, dip=fm.dip_1, rake=fm.rake_1,
        rms_angle=noted("fault plane uncertainty"), aux_rms_angle=noted("auxiliary plane uncertainty"),
        n_acceptable=fm.n_acceptable, gap=fm.azimuthal_gap))


def seis_run(run, n_trials=30, seed=0):
    """seis's preferred mechanisms of `run`, as scripts/01_mechanisms.py runs it."""
    if run == "1" and n_trials > 1:
        varied = example1.events.event_id[~example1.events.event_id.isin(EXACT)]
        return pd.concat([seis_run1(example1.select(varied), n_trials, seed),
                          seis_run1(example1.select(EXACT), 1, seed)], ignore_index=True)
    *inputs, kwargs = catalog_inputs(run, n_trials)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(hash.legacy.focal_mechanisms(*inputs, **kwargs, n_trials=n_trials, seed=seed).catalog)


def seis_run1(catalog, n_trials, seed):
    """Example 1 for some of its events."""
    kwargs = catalog_inputs("1", n_trials)[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(hash.legacy.focal_mechanisms(catalog, **kwargs, n_trials=n_trials, seed=seed).catalog)


def seis_engine(run, grid=None, rays=None, n_trials=1, seed=0):
    """seis's engine on the observations of `run`, which also returns the planes' uncertainties
    unrounded and the rays it used: traced in tables of another `grid` (V12_GRID; None: seis's). `rays`
    replaces values of the observations as in hash_seis; with takeoff_hash no table is used.
    Returns the preferred solutions and the used rays (event_index, observation, azimuth, takeoff_hash)."""
    catalog, station_table, use, kwargs = catalog_inputs(run)
    sp = kwargs.pop("sp_ratios", None)
    params = {k: v for k, v in (SETTINGS | kwargs.pop("settings")).items() if k not in ("sazi", "sthe", "dep2")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = collect(catalog, station_table, use is not None, sp_ratios=sp, takeoff_uncertainty=None,
                         bottom=100000.0 if use else None)
    ev = inputs.events
    obs = inputs.observations
    if rays is not None:
        obs = obs.assign(**{k: rays[k].to_numpy() for k in ("azimuth", "distance", "log_sp") if k in rays})
    if run == "1":  # the rays of EXACT have no errors
        varied = ~np.repeat(ev.event_id.isin(EXACT).to_numpy(), np.diff(inputs.offsets))
        source = dict(takeoff=obs.takeoff, azimuth_sigma=1.0 * varied, takeoff_sigma=obs.takeoff_sigma * varied)
    elif rays is not None and "takeoff_hash" in rays:
        source = dict(takeoff=180 - rays.takeoff_hash.to_numpy(), azimuth_sigma=np.zeros(len(obs)),
                      takeoff_sigma=np.zeros(len(obs)))
    else:
        tables = []
        for m in use:
            if grid is None:
                tables.append(takeoff_table(m, 0.0, 100000.0, 300000.0))
            else:
                x = points(m, 0.0, 200000.0)
                tables.append(TakeoffTable(np.ascontiguousarray(x["depth"]), np.ascontiguousarray(x["vp"]),
                                           min_depth=0.0, **grid))
        source = dict(tables=tables, depth=ev.depth, depth_sigma=ev.depth_error)
    params = dict(min_picks=8, max_azimuthal_gap=90.0, max_takeoff_gap=60.0) | params | kwargs
    r = engine(obs.azimuth, obs.distance, obs.polarity, obs.impulsive, inputs.offsets, log_sp_ratio=obs.log_sp,
               random_stream=ev.random_stream, **source, **params, n_trials=n_trials, seed=seed, use_sp_ratios=sp is not None,
               legacy_hash_v12=True)
    i, ids = r["solution_event"], ev.event_id.to_numpy()
    best = preferred(dict(
        event_id=ids[i], grade=r["solution_quality"], n=r["n_polarities"][i], ratios=r["n_sp_ratios"][i],
        misfit=r["misfit_fraction"], n_acceptable=r["n_acceptable"][i],
        rms_angle=np.round(r["fault_plane_uncertainty"]), aux_rms_angle=np.round(r["aux_plane_uncertainty"]),
        rms_full=r["fault_plane_uncertainty"], aux_rms_full=r["aux_plane_uncertainty"],
        **{k: r[k] for k in ("strike", "dip", "rake", "probability")}))
    return best, pd.DataFrame(dict(
        event_index=r["used_event"], observation=r["used_observation"] - inputs.offsets[r["used_event"]],
        azimuth=r["used_azimuth"] % 360, takeoff_hash=180 - r["used_takeoff"]))


def seis_full(run, seed, as_run=None):
    """seis_run's mechanisms with the planes' uncertainties unrounded, which only the engine returns: it
    has to give the same mechanisms."""
    x = seis_run(run, seed=seed) if as_run is None else as_run
    y = seis_engine(run, n_trials=30, seed=seed)[0]
    assert len(x) == len(y) == 24 and rotations(x, y).max() < 1e-6, (run, seed)
    return x.merge(y[["event_id", "rms_full", "aux_rms_full"]], on="event_id", validate="1:1")


def reordered(catalog, order):
    """`catalog` with its events in `order` (positions); every table else unchanged."""
    return catalog.replace(events=catalog.events.iloc[order].reset_index(drop=True))


def oracle_catalog(run):
    """hash_seis (SEIS_BIN_DIR) on the catalog inputs seis received, as seis's oracle tests run it."""
    *inputs, kwargs = catalog_inputs(run)
    settings = {k: v for k, v in kwargs["settings"].items() if k != "nmax0"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(original(*inputs, **kwargs | dict(settings=settings)))


FIELDS = {"azimuth": 0, "takeoff_hash": 1, "distance": 4, "log_sp": 7}  # of an observation line of hash.inp


def in_full(path, rays):
    """Rewrite the observation lines of write_input's file `path` with the values of `rays` (one row
    per observation, in order) written in full instead of with write_input's 3 (angles), 4 (km) and 5
    (log10 S/P) decimals. hash_seis reads them list-directed, into single precision."""
    lines, j = Path(path).read_text().splitlines(), 0
    for i, line in enumerate(lines):
        x = line.split()
        if len(x) == 8:  # an observation; an event's line has 7 fields
            for k, f in FIELDS.items():
                if k in rays:
                    x[f] = repr(float(rays[k].iat[j] / (1000.0 if k == "distance" else 1.0)))
            lines[i], j = " ".join(x), j + 1
    assert j == len(rays)
    Path(path).write_text("\n".join(lines) + "\n")


def without_errors(path, events):
    """Rewrite write_input's file `path` with errors of 0 for the rays of `events` (True or False for
    each, in order), as HASH reads the blanks of a phase file."""
    lines, k = Path(path).read_text().splitlines(), -1
    for i, line in enumerate(lines):
        x = line.split()
        if len(x) == 7:  # an event
            k += 1
        elif events[k]:
            x[2] = x[3] = "0"  # of the azimuth and of the takeoff angle
            lines[i] = " ".join(x)
    assert k + 1 == len(events)
    Path(path).write_text("\n".join(lines) + "\n")


def hash_seis(run, binary=REFERENCE, n_trials=30, shift=0, rays=None, exact=False, drop=None, files_as_given=False,
              blank_errors=0):
    """hash_seis (`binary`) on the observations seis received for `run`, events cyclically shifted by
    `shift`, as seis.test.reference.hash runs it (its _run, written out to choose the program and
    to keep what it prints). `rays` (one row per observation) replaces any of the
    observations' azimuth, distance (m), takeoff angle (takeoff_hash, from the upward vertical; then no
    model is used) and log10 S/P ratio (log_sp), written with write_input's decimals or, with `exact`,
    in full. `drop` leaves that event out (after `rays` are placed). With `files_as_given` HASH reads
    the vz files themselves, not the models seis read from them. The rays of EXACT get no error, or with `blank_errors`
    None those seis takes where there is none. Returns the preferred solutions, the acceptable planes, the first trial's rays and the inputs."""
    catalog, station_table, use, kwargs = catalog_inputs(run)
    sp = kwargs.get("sp_ratios")
    order = np.roll(np.arange(len(catalog.events)), -shift)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = collect(reordered(catalog, order), station_table, use is not None, sp_ratios=sp,
                         takeoff_uncertainty=None, bottom=100000.0 if use else None)
    given = rays is not None and "takeoff_hash" in rays
    if rays is not None:
        assert shift == 0 and len(rays) == len(inputs.observations)
        obs = inputs.observations.copy()
        for k in ("azimuth", "distance", "log_sp"):
            if k in rays:
                obs[k] = rays[k].to_numpy()
        if given:
            obs["takeoff"] = 180 - rays.takeoff_hash.to_numpy()  # HASH measures from the upward vertical
        inputs = dataclasses.replace(inputs, observations=obs)
    if drop is not None:
        k = int(np.flatnonzero(inputs.events.event_id.to_numpy() == drop)[0])
        a, b = inputs.offsets[k], inputs.offsets[k + 1]
        rest = np.r_[0:a, b:len(inputs.observations)]
        inputs = dataclasses.replace(
            inputs, events=inputs.events.drop(index=inputs.events.index[k]).reset_index(drop=True),
            observations=inputs.observations.iloc[rest].reset_index(drop=True),
            offsets=np.concatenate([inputs.offsets[:k + 1], inputs.offsets[k + 2:] - (b - a)]))
        rays = None if rays is None else rays.iloc[rest].reset_index(drop=True)
    with tempfile.TemporaryDirectory() as wd:
        write_input(Path(wd, "hash.inp"), inputs, azimuth_uncertainty=kwargs["settings"].get("sazi", 5))
        if exact:
            in_full(Path(wd, "hash.inp"), rays)
        if run == "1" and blank_errors is not None:
            without_errors(Path(wd, "hash.inp"), inputs.events.event_id.isin(EXACT).to_numpy())
        files = []
        for k, model in enumerate([] if given or use is None else use):
            files.append(f"vz{k + 1}.txt")
            if files_as_given:
                shutil.copy(root / model_files(run)[k], Path(wd, files[-1]))
            else:
                _velocity_file(Path(wd, files[-1]), model)
        gaps = f"{kwargs.get('max_azimuthal_gap', 90)} {kwargs.get('max_takeoff_gap', 60)}"
        line = (f"{kwargs.get('min_picks', 8)} {gaps} {options['settings']['dang']} {n_trials} 500 "
                f"{options['bad_fraction']} {kwargs['max_station_distance'] / 1000.0} 45 0.25")
        stdin = ["hash.inp", "hash.out", line, f"{int(sp is not None)} 0.3", str(int(bool(files)))]
        stdin += [str(len(files)), *files] if files else []
        proc = subprocess.run([str(binary)], input=("\n".join(stdin) + "\n").encode(), cwd=wd, capture_output=True,
                              timeout=600)
        if proc.returncode or not Path(wd, "hash.out").exists():
            raise RuntimeError(f"{binary} failed: {proc.stderr[-500:].decode(errors='replace')}")
        mechs, planes, obs = read_output(Path(wd, "hash.out"))
    ids = inputs.events.event_id.to_numpy()
    rows = [dict(event_id=ids[m.index], grade=m.quality, n=m.n_polarities, ratios=m.n_sp_ratios, misfit=m.misfit,
                 probability=m.probability, strike=m.strike, dip=m.dip, rake=m.rake,
                 rms_angle=int(f"{m.fault_plane_uncertainty:.0f}"), aux_rms_angle=int(f"{m.aux_plane_uncertainty:.0f}"),
                 rms_full=m.fault_plane_uncertainty, aux_rms_full=m.aux_plane_uncertainty,
                 n_acceptable=m.n_acceptable, gap=m.azimuthal_gap)
            for m in mechs if m.solution == 1 and m.quality not in ("E", "F") and m.strike < 999]
    return preferred(rows), planes, obs, inputs


def blocks(path):
    """The event blocks of a phase file (header, picks, terminator)."""
    out, cur = [], []
    for line in Path(path).read_text().splitlines(keepends=True):
        cur.append(line)
        if line[:4].strip() == "" and len(cur) > 1:
            out.append(cur)
            cur = []
    assert not "".join(cur).strip()
    return out


def readings_once(block):
    """An event block with the first of each channel's readings, as seis takes them."""
    seen, out = set(), [block[0]]
    for line in block[1:-1]:
        if line[:13] not in seen:  # station, network, component
            out.append(line)
        seen.add(line[:13])
    return out + block[-1:]


def run_driver(n, control, shift=0, bindir=V12["O3"], drop=None, once=False):
    """Run hash_driver<n> of `bindir` with the control lines in a fresh folder holding the example
    files; with `shift`, the events of the phase file are cyclically shifted, so the random stream
    gives each event other numbers (hash_driver3 reopens the amplitude file for each event, so its
    order does not matter); `drop` leaves that event out of the phase file and `once` the second reading
    of a channel (one, SIP of event 3150947). Returns the solutions
    (multiples included), the acceptable planes (drivers 1 and 2) and what it printed."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in root.iterdir():
            if f.is_file():
                shutil.copy(f, tmp)
        if shift or drop is not None or once:
            phase = "north1.phase" if n == 1 else "north2.phase"
            b = [x for x in blocks(root / phase) if x[0].split()[-1] != drop]
            assert drop is None or len(b) == len(blocks(root / phase)) - 1
            Path(tmp, phase).write_text("".join(
                "".join(readings_once(x) if once else x) for x in b[shift:] + b[:shift]))
        proc = subprocess.run([str(bindir / f"hash_driver{n}")], input="\n".join(control) + "\n",
                              cwd=tmp, capture_output=True, text=True, timeout=600)
        if proc.returncode:
            raise RuntimeError(f"hash_driver{n} failed: {proc.stderr[-500:]}")
        rows = read_out(Path(tmp, control[{1: 2, 2: 3, 3: 5}[n]]).read_text(), n == 3)
        planes = read_planes(Path(tmp, control[{1: 3, 2: 4}[n]]).read_text()) if n < 3 else None
        return rows, planes, proc.stdout


def driver(n, control, shift=0, bindir=V12["O3"]):
    """A sample driver's preferred solutions as its mechanism file prints them (whole degrees)."""
    return preferred(run_driver(n, control, shift, bindir)[0])


def driver_full(n, control, shift=0, bindir=V12["O3"], drop=None, once=False):
    """A sample driver's preferred solutions with the angles of its standard output (in full)."""
    rows, _, log = run_driver(n, control, shift, bindir, drop, once)
    return preferred(exact_angles(rows, log))


def read_out(text, sp):
    """A sample driver's mechanism file (the format of example1.out to example3.out)."""
    rows = []
    for line in text.splitlines():
        x = line.split()
        rows.append(dict(event_id=x[0], strike=float(x[21]), dip=float(x[22]), rake=float(x[23]),
                         rms_angle=int(x[24]), aux_rms_angle=int(x[25]),
                         n=int(x[26]), misfit=int(x[27]) / 100, grade=x[28], probability=int(x[29]) / 100,
                         stdr=int(x[30]) / 100, ratios=int(x[31]) if sp else 0,
                         sp_misfit=int(x[32]) / 100 if sp else 0.0, multiple=line.rstrip().endswith("*")))
    return rows


def read_planes(text):
    """A sample driver's acceptable planes (its second output file): per event a header line, with
    the event ID 15th, then the first maxout of the mechanisms it returned (at most 500), printed with
    two decimals. (The header's count is not that number: MECH_PROB changes it.)"""
    sets, event = {}, None
    for line in text.splitlines():
        x = line.split()
        if line.startswith("     ") and len(x) == 9:
            sets[event].append(tuple(map(float, x[:3])))
        else:
            event = x[14]
            sets[event] = []
    return {k: pd.DataFrame(v, columns=["strike", "dip", "rake"]) for k, v in sets.items()}


def exact_angles(rows, stdout):
    """A sample driver's solutions (read_out's rows, in the driver's order) with the angles it prints
    in full on its standard output ("cid = <event> <solution> mech = <strike> <dip> <rake>", single
    precision) instead of the whole degrees (NINT) of its mechanism file. The diagnostic copies print
    the planes' uncertainties in full too ("VAR <event> <solution> <plane> <auxiliary plane>")."""
    var = {(m[1], int(m[2])): (float(m[3]), float(m[4]))
           for m in re.finditer(r"VAR\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)", stdout)}
    mech = {(m[1], int(m[2])): [float(v) for v in m.group(3, 4, 5)]
            for m in re.finditer(r"cid =\s+(\d+)\s+(\d+)\s+mech =\s+(\S+)\s+(\S+)\s+(\S+)", stdout)}
    out, seen = [], {}
    for r in rows:
        seen[r["event_id"]] = seen.get(r["event_id"], 0) + 1
        sdr = mech.pop((r["event_id"], seen[r["event_id"]]))
        assert all(abs(v - r[k]) <= .5 for v, k in zip(sdr, angles)), r["event_id"]  # the file's NINT
        out.append(dict(r, **dict(zip(angles, sdr))))
        if var:
            full = var.pop((r["event_id"], seen[r["event_id"]]))
            assert abs(full[0] - r["rms_angle"]) <= .5 and abs(full[1] - r["aux_rms_angle"]) <= .5, r["event_id"]
            out[-1].update(rms_full=full[0], aux_rms_full=full[1])
    assert not mech and not var
    return out


def driver_diagnostic(n, control, **kwargs):
    """driver_full of the diagnostic copy, which has to print every solution of the unmodified -O3 driver,
    in full, given the same control, shift and readings."""
    rows, _, log = run_driver(n, control, bindir=DIAGNOSTIC, **kwargs)
    rows_own, _, log_own = run_driver(n, control, bindir=V12["O3"], **kwargs)
    x, own = pd.DataFrame(exact_angles(rows, log)), pd.DataFrame(exact_angles(rows_own, log_own))
    assert x[own.columns].equals(own), (n, control, kwargs)
    return preferred(x)


def driver_reading(stdout):
    """The first trial's observations a sample driver prints for each event, in its order (those it
    uses, polarities first): hash_driver2 "k station azimuth takeoff polarity", then "cid = <event>
    npol = <n>"; the diagnostic hash_driver3 (40_build_hash_drivers.sh, O3-rays) "RAY k station
    network channel azimuth takeoff polarity log10-S/P" (0 for a polarity), then "<event> <npol>
    <polarities> <S/P ratios>". Takeoff angles from the upward vertical."""
    out, cur = {}, []
    for line in stdout.splitlines():
        x = line.split()
        if x[:1] == ["RAY"]:
            cur.append(dict(station=x[2], network=x[3], channel=x[4], azimuth=float(x[5]),
                            takeoff_hash=float(x[6]), polarity=int(x[7]), log_sp=float(x[8])))
            continue
        m = re.match(r"\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(-?\d+)\s*$", line)
        if m:
            cur.append(dict(station=m[2], azimuth=float(m[3]), takeoff_hash=float(m[4]), polarity=int(m[5])))
            continue
        m = (re.match(r"\s*cid =\s+(\d+)\s+npol =\s+(\d+)\s*$", line)
             or re.match(r"\s*(\d+)\s+(\d+)\s+\d+\s+\d+\s*$", line))
        if m:
            assert len(cur) == int(m[2]), m[1]
            out[m[1]] = pd.DataFrame(cur)
            cur = []
    return out


def control(n, models=None, n_trials=None):
    """Example n's control lines, with another model list or number of trials."""
    c = [s for s in controls[n - 1] if s.strip()]
    if n_trials is not None:
        c[{1: 8, 2: 9, 3: 8}[n]] = str(n_trials)  # the line of nmc
    if models is not None:
        k = next(i for i, s in enumerate(c) if s.startswith("vz.")) - 1  # the number of models
        c = c[:k] + [str(len(models))] + list(models)
    return c


def file_control(run, n_trials=None):
    """The control lines of `run` for its sample driver: the story's model, or all five."""
    n = int(run[0])
    return n, control(n, models=None if n == 1 else model_files(run), n_trials=n_trials)


def rotations(x, y):
    """Kagan angle between the preferred mechanisms of x and y, by event (Series)."""
    m = x.merge(y, on="event_id", suffixes=("_x", "_y"))
    return pd.Series([source.kagan_angle(r.strike_x, r.dip_x, r.rake_x, r.strike_y, r.dip_y, r.rake_y)
                      for r in m.itertuples()], index=m.event_id)


def bundled(run):
    """The original's bundled output example<n>.out, preferred solutions."""
    return preferred(read_out((root / f"example{run[0]}.out").read_text(), run[0] == "3"))


KEEP = ["event_id", "strike", "dip", "rake", "grade", "n", "ratios", "misfit", "probability", "rms_angle",
        "aux_rms_angle"]


def joined(x, y, prefix):
    return x[KEEP].merge(y[KEEP], on="event_id", how="outer", suffixes=("", "_" + prefix))


def relative(a, b):
    """The largest |a - b| / |b| over the values where b is not 0 (from 0, a relative difference
    means nothing; the count of such values is reported beside it)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = b != 0
    return float((np.abs(a - b)[keep] / np.abs(b[keep])).max())


# every field of a solution line the sample drivers print, the event's line aside (the same input)
PRINTED = ["strike", "dip", "rake", "rms_angle", "aux_rms_angle", "n", "misfit", "grade", "probability", "stdr",
           "ratios", "sp_misfit", "multiple"]
angles = ["strike", "dip", "rake"]


def same_angles_and_grade(x, y):
    """By event of x: its printed angles (whole degrees) and grade equal y's, rounded."""
    m = x.merge(y, on="event_id", suffixes=("", "_other"))
    return ((m[angles].to_numpy() == m[[k + "_other" for k in angles]].round().to_numpy()).all(1)
            & (m.grade == m.grade_other).to_numpy())


def same_printed(x, y):
    """By event: every field the drivers print is the same (both printed by a driver)."""
    m = x.merge(y, on="event_id", suffixes=("", "_other"))
    return np.all([(m[k] == m[k + "_other"]).to_numpy() for k in PRINTED], axis=0)


def printed_alike(seis, printed):
    """By event of seis: its mechanism, rounded to whole degrees on either nodal plane, is the
    driver's as printed (the drivers print whole degrees)."""
    m = seis.merge(printed, on="event_id", suffixes=("", "_other"))
    pr = m[[k + "_other" for k in angles]].to_numpy()
    planes = m[angles].to_numpy()
    aux = np.array([aux_plane(*x) for x in planes])
    return pd.Series((planes.round() == pr).all(1) | (aux.round() == pr).all(1), index=m.event_id)


def stats(x, y):
    """Median and largest rotation between x and y, and the events above 0.1 degree."""
    r = rotations(x, y)
    return dict(events=len(r), median_rotation=r.median(), largest_rotation=r.max(), above_0_1=int((r > .1).sum()))


# --- 1. seis as run: the copy of the decoding reproduces results/example<run>.csv -------------
as_run = {}
for run in RUNS:
    s = seis_run(run)
    study = pd.read_csv(OUT / f"example{run}.csv", dtype={"event_id": str})
    study = study[~study.secondary]
    m = study.merge(s, on="event_id", suffixes=("", "_now"))
    assert len(m) == 24 and len(s) == 24, run
    for k in ("strike", "dip", "rake", "misfit", "probability"):
        assert np.allclose(m[k], m[k + "_now"], rtol=0, atol=1e-9), (run, k)
    assert (m.grade == m.grade_now).all() and (m.n == m.n_now).all() and (m.ratios == m.ratios_now).all(), run
    as_run[run] = s
seis_reals = {run: [seis_full(run, k, as_run[run] if k == 0 else None) for k in range(REALIZATIONS)] for run in RUNS}
# every origin lies inside v1.2's tables (0 to 39 km), so no run here leaves them
assert cat.origins.depth.max() < V12_GRID["max_depth"]

# --- 2. The original as distributed: HASH v1.2's sample drivers on the story's files ----------
# originals: as the mechanism files print them (whole degrees), compared with the bundled outputs and
# between builds; originals_full: the angles of the drivers' standard output, compared with seis.
originals, originals_full, first_rows, outside = {}, {}, {}, {}
for run in FILE_RUNS:
    n, c = file_control(run)
    for build in V12:
        reals, reals_full = [], []
        # -O0: one realization, compared with -O3 and the bundled outputs only (section 3)
        for k in SHIFTS if build == "O3" else SHIFTS[:1]:
            rows, _, log = run_driver(n, c, shift=k, bindir=V12[build])
            reals.append(preferred(rows))
            full = pd.DataFrame(exact_angles(rows, log))
            if build == "O3":  # the uncertainties in full, from the copy that prints the same otherwise
                rows_d, _, log_d = run_driver(n, c, shift=k, bindir=DIAGNOSTIC)
                more = pd.DataFrame(exact_angles(rows_d, log_d))
                assert more[full.columns].equals(full), (run, k)
                full = more
            reals_full.append(preferred(full))
            if k == 0:
                first_rows[run, build] = rows
                # GET_TTS answers 999 for a trial depth outside the table, which hash_driver2 and 3 do not clamp
                outside[run, build] = log.count("outside of velocity table depth range")
        originals[run, build], originals_full[run, build] = reals, reals_full
# rot.inc: the build with a 5-degree smallest spacing prints the same, field for field
rot5 = {run: int(same_printed(preferred(run_driver(*file_control(run), bindir=BUILD / "v1.2-rot5" / "O3")[0]),
                              originals[run, "O3"][0]).sum()) for run in FILE_RUNS}
assert all(v == 24 for v in rot5.values()), rot5

# --- 3. Like for like: hash_seis with seis's tables, on what the study gave seis --------------
like = {}
for run in RUNS:
    like[run] = [hash_seis(run, shift=k)[0] for k in SHIFTS]
    # as seis's tests run it (which has no rays without errors)
    plain = hash_seis(run, blank_errors=None)[0] if run == "1" else like[run][0]
    both = oracle_catalog(run).merge(plain, on="event_id", suffixes=("", "_d"))
    assert len(both) == 24 and all((both[k] == both[k + "_d"]).all() for k in KEEP[1:]), run
# hash_seis built with -O0, for section 8 only: at -O0 HASH v1.2's FOCALAMP_MC reads a stale step of its S/P
# tables after its first call (seis's vendor/README.md), so the -O0 builds are not compared with seis
# the models seis read are those of HASH's files: with the files themselves hash_seis gives the same
for run in ("2", "3", "2_all", "3_all"):
    x = hash_seis(run, files_as_given=True)[0]
    assert x.reset_index(drop=True).equals(like[run][0].reset_index(drop=True)), run
like_O0 = {run: hash_seis(run, SEIS_TABLES_O0)[0] for run in ("2", "3", "2_all", "3_all")}

summary = []
for run in RUNS:
    o, s, ref = like[run][0], as_run[run], bundled(run)
    df = joined(s, o, "oracle")
    df["seis_oracle"] = df.event_id.map(rotations(s, o))
    df["oracle_bundled"] = df.event_id.map(rotations(o, ref))
    df["seis_bundled"] = df.event_id.map(rotations(s, ref))
    if run in FILE_RUNS:
        for build, tag in (("O3", "original"), ("O0", "original_O0")):
            x = originals[run, build][0]
            df = df.merge(x[KEEP].rename(columns={k: f"{k}_{tag}" for k in KEEP[1:]}), on="event_id", how="left")
            df[f"{tag}_bundled"] = df.event_id.map(rotations(x, ref))
            if build == "O3":  # -O0 is not compared with seis (section 3)
                full = originals_full[run, build][0]
                df[f"seis_{tag}"] = df.event_id.map(rotations(s, full))
                df = df.merge(full[["event_id", *angles]].rename(columns={k: f"{k}_{tag}_full" for k in angles}),
                              on="event_id", how="left")
    df.to_csv(OUT / f"oracle_example{run}.csv", index=False)
    med, tail = (10, 25) if run == "1" else (15, 35)
    summary.append(dict(
        run=run, program="hash_seis, seis's tables", solutions=len(o),
        polarities=o.n.sum(), ratios=o.ratios.sum(), median_misfit=o.misfit.median(),
        **{g: o.grade.eq(g).sum() for g in "ABCD"},
        median_rotation_bundled=df.oracle_bundled.median(), largest_rotation_bundled=df.oracle_bundled.max(),
        within_tail_bundled=df.oracle_bundled.le(tail).sum(), tail=tail,
        same_polarity_counts=(df.n == df.n_oracle).sum(), same_ratio_counts=(df.ratios == df.ratios_oracle).sum(),
        same_grades=(df.grade == df.grade_oracle).sum(),
        median_rotation_seis=df.seis_oracle.median(), largest_rotation_seis=df.seis_oracle.max(),
        largest_misfit_difference=(df.misfit - df.misfit_oracle).abs().max(),
        largest_probability_difference=(df.probability - df.probability_oracle).abs().max(),
        largest_relative_misfit_difference=relative(df.misfit, df.misfit_oracle),
        oracle_misfits_zero=int((df.misfit_oracle == 0).sum()),
        largest_relative_probability_difference=relative(df.probability, df.probability_oracle)))
pd.DataFrame(summary).to_csv(OUT / "oracle_summary.csv", index=False)

original_rows = []
for run in FILE_RUNS:
    ref, s, tail = bundled(run), as_run[run], 25 if run == "1" else 35
    for build in V12:
        o = originals[run, build][0]
        m = o.merge(s, on="event_id", suffixes=("", "_seis"))
        rb, rs = rotations(o, ref), rotations(s, originals_full[run, build][0])
        # -O0 is compared with the bundled output and with -O3, not with seis (section 3)
        vs_seis = dict(
            same_polarity_counts=int((m.n == m.n_seis).sum()), same_ratio_counts=int((m.ratios == m.ratios_seis).sum()),
            same_grades=int((m.grade == m.grade_seis).sum()),
            median_rotation_seis=rs.median(), largest_rotation_seis=rs.max(),
            seis_identical_as_printed=int(printed_alike(s, o).sum()))
        if build != "O3":
            vs_seis = dict.fromkeys(vs_seis, np.nan)
        original_rows.append(dict(
            run=run, program=f"hash_driver{run[0]}, v1.2, -{build}", solutions=len(o), polarities=o.n.sum(),
            ratios=o.ratios.sum(), **{g: o.grade.eq(g).sum() for g in "ABCD"}, median_misfit=o.misfit.median(),
            identical_printed_bundled=int(same_printed(o, ref).sum()),
            same_angles_and_grade_bundled=int(same_angles_and_grade(o, ref).sum()),
            median_rotation_bundled=rb.median(), largest_rotation_bundled=rb.max(), within_tail_bundled=int(rb.le(tail).sum()),
            **vs_seis,
            identical_printed_O0_O3=int(same_printed(originals[run, "O0"][0], originals[run, "O3"][0]).sum()),
            trial_depths_outside_table=outside[run, build], rot5_identical=rot5[run] if build == "O3" else np.nan))
pd.DataFrame(original_rows).to_csv(OUT / "oracle_original.csv", index=False)
pd.DataFrame([dict(run=run, build=build, **r) for (run, build), rows in first_rows.items() for r in rows]).to_csv(
    OUT / "oracle_original_solutions.csv", index=False)  # multiples included

# --- 4. Monte-Carlo noise: eight realizations of each program --------------------------------
# With seis's diff_mc.rs's statistics (PORTING.md, "Differential tests and tolerances"): its median (the
# upper middle value), the uncertainty as the mean of the two planes' RMS angles, its standard error of
# the bias. diff_mc.rs compares two realizations of each program (one oracle-oracle pair, two
# seis-oracle pairs); here eight: each statistic per pair, averaged over the pairs. The uncertainties
# are not rounded: seis's are its engine's, hash_seis prints two decimals, and those of the sample drivers
# are the diagnostic copies'.
noise, grades, mc_limits = [], [], {}


def upper_median(v):
    """diff_mc.rs's median: the value at rank floor(n / 2) of the sorted values (the upper middle)."""
    v = np.sort(np.asarray(v, float))
    return float(v[min(int(len(v) * .5), len(v) - 1)])


def uncertainty(r):
    """diff_mc.rs's uncertainty of a solution: the mean of its two planes' RMS angles."""
    return (r.rms_full + r.aux_rms_full) / 2


def pair_diffs(x, y):
    """Per event, x minus y: probability and uncertainty (diff_mc.rs's dprob and dvar)."""
    m = x.assign(var=uncertainty(x)).merge(y.assign(var=uncertainty(y)), on="event_id")
    return (m.probability_x - m.probability_y).to_numpy(), (m.var_x - m.var_y).to_numpy()


def pair_stats(x, y):
    m = x.merge(y, on="event_id")
    rot = rotations(x, y)
    dprob, dvar = pair_diffs(x, y)
    return dict(median=upper_median(rot), mean=rot.mean(), probability=np.abs(dprob).mean(),
                uncertainty=np.abs(dvar).mean(), grades=int((m.grade_x != m.grade_y).sum()), rot=rot)


def bias(s, o, k):
    """diff_mc.rs's bias test for k ("probability" or "uncertainty"): the mean over events of seis's
    mean minus the oracle's mean over the R realizations, and its standard error from the spread of
    the per-event differences between realizations of each program, s^2 = sd^2 / 2 (diff_mc.rs:
    sqrt((sd_o^2 + sd_r^2) / 4 / n) for R = 2; in general sqrt((sd_o^2 + sd_r^2) / (2 R) / n))."""
    col = (lambda r: r.set_index("event_id").probability) if k == "probability" else (
        lambda r: uncertainty(r).set_axis(r.event_id))
    a = pd.concat([col(r) for r in s], axis=1)
    b = pd.concat([col(r) for r in o], axis=1).loc[a.index]
    d = a.mean(axis=1) - b.mean(axis=1)
    i = 0 if k == "probability" else 1
    sd_o = np.std(np.concatenate([pair_diffs(o[j], o[0])[i] for j in range(1, len(o))]), ddof=1)
    sd_r = np.std(np.concatenate([pair_diffs(s[j], s[0])[i] for j in range(1, len(s))]), ddof=1)
    se = np.sqrt((sd_o ** 2 + sd_r ** 2) / (2 * len(s)) / len(d))
    return float(d.mean()), float(se)


def monte_carlo(run, oracle, o, s):
    """diff_mc.rs's comparison of the realizations o of an oracle with seis's s."""
    assert all(len(r) == 24 for r in o + s), run  # no failures on either side
    pairs = {"oracle-oracle": [(o[0], o[k]) for k in range(1, REALIZATIONS)],
             "seis-seis": [(s[0], s[k]) for k in range(1, REALIZATIONS)],
             "seis-oracle": [(s[k], o[k]) for k in range(REALIZATIONS)]}
    means = {}
    for kind, pp in pairs.items():
        st = [pair_stats(x, y) for x, y in pp]
        rot = pd.concat([x["rot"] for x in st])
        means[kind] = {k: float(np.mean([x[k] for x in st])) for k in ("median", "mean", "probability",
                                                                        "uncertainty", "grades")}
        noise.append(dict(run=run, oracle=oracle, pair=kind, pairs=len(pp), events=len(rot),
                          median_rotation=rot.median(), p90_rotation=rot.quantile(.9), largest_rotation=rot.max(),
                          mean_of_median_rotations=means[kind]["median"], mean_of_mean_rotations=means[kind]["mean"],
                          probability_difference_mean=means[kind]["probability"],
                          uncertainty_difference_mean=means[kind]["uncertainty"],
                          grade_disagreements_mean=means[kind]["grades"]))
    so, oo = means["seis-oracle"], means["oracle-oracle"]
    limits = {f"{k} ({what})": (1.25 * oo[k] + add, so[k]) for k, what, add in (
        ("median", "median rotation, degrees", 1), ("mean", "mean rotation, degrees", 1),
        ("probability", "mean absolute probability difference", .01),
        ("uncertainty", "mean absolute difference of the planes' mean RMS angle, degrees", .5))}
    limits["grade disagreements"] = (oo["grades"] + 2, so["grades"])
    out = {k: dict(tolerance=t, observed=v, met=bool(v <= t)) for k, (t, v) in limits.items()}
    for k in ("probability", "uncertainty"):
        b, se = bias(s, o, k)
        out[f"{k} bias"] = dict(tolerance=f"within 3 standard errors ({3 * se:.4f})", observed=b,
                                met=bool(abs(b) <= 3 * se))
    out["failure disagreements"] = dict(tolerance=1, observed=0, met=True)
    out["all met"] = all(v["met"] for v in out.values())
    mc_limits.setdefault(oracle, {})[run] = out
    for side, rs in (("oracle", o), ("seis", s)):
        for k, r in enumerate(rs):
            grades.append(dict(run=run, oracle=oracle, program=side, realization=k,
                               **{g: r.grade.eq(g).sum() for g in "ABCD"},
                               median_misfit=r.misfit.median(), mean_probability=r.probability.mean()))


LIKE, ORIG = "hash_seis, seis's tables, -O3", "sample drivers, v1.2, -O3"
for run in RUNS:
    if run == "3_open":
        continue  # identical to 3 on both sides (no event has a gap beyond the limits)
    monte_carlo(run, LIKE, like[run], seis_reals[run])
    monte_carlo(run, ORIG, originals_full[run, "O3"], seis_reals[run])
# (saved after section 6c)
# each realization against the bundled outputs: how much of the results table is one draw
against_bundled = []
for run in FILE_RUNS:
    tail = 25 if run == "1" else 35
    for program, rs in (("seis", seis_reals[run]), ("sample driver, v1.2, -O3", originals[run, "O3"])):
        for k, r in enumerate(rs):
            rot = rotations(r, bundled(run))
            against_bundled.append(dict(run=run, program=program, realization=k, median_rotation=rot.median(),
                                        largest_rotation=rot.max(), tail=tail, within_tail=int(rot.le(tail).sum()),
                                        positive_rake=int(r.rake.between(0, 180).sum())))
pd.DataFrame(against_bundled).to_csv(OUT / "oracle_realizations.csv", index=False)

# --- 5. One trial, like for like: nothing random (2_all and 3_all use only their first model) ---
# Example 1 also against hash_driver1, which reads the rays from the same file (with one reading of SIP in
# event 3150947, as seis takes it). It does not print the number of acceptable mechanisms.
DRIVER1 = "1, hash_driver1"
single, single_oracle = [], {}
for run in ("1", DRIVER1, "2", "3"):
    s = seis_run(run[0], n_trials=1)
    o = (driver_full(1, control(1, n_trials=1), once=True).assign(n_acceptable=np.nan) if run == DRIVER1
         else hash_seis(run, n_trials=1)[0])
    single_oracle[run] = o
    df = joined(s, o, "oracle")
    df["rotation"] = df.event_id.map(rotations(s, o))
    o = o if "gap" in o else o.assign(gap=np.nan)  # hash_driver1 does not print it
    count = ["event_id", "n_acceptable", "gap"]
    df = df.merge(s[count], on="event_id").merge(o[count], on="event_id", suffixes=("", "_oracle"))
    df.insert(0, "run", run)
    single.append(df)
    if run in ("2", "3"):  # the gaps again, with the rays' azimuths and distances in full, not write_input's decimals
        full = hash_seis(run, n_trials=1, exact=True,
                         rays=hash_seis(run, n_trials=1)[3].observations[["azimuth", "distance", "log_sp"]])[0]
        df["gap_oracle_input_in_full"] = df.event_id.map(full.set_index("event_id").gap)
single = pd.concat(single, ignore_index=True)
single.to_csv(OUT / "oracle_single_trial.csv", index=False)
pd.DataFrame([dict(
    run=run, events=len(g), same_polarity_counts=(g.n == g.n_oracle).sum(),
    same_ratio_counts=(g.ratios == g.ratios_oracle).sum(), same_grades=(g.grade == g.grade_oracle).sum(),
    median_rotation=g.rotation.median(), largest_rotation=g.rotation.max(),
    above_0_1=(g.rotation > .1).sum(), above_1=(g.rotation > 1).sum(),
    largest_probability_difference=(g.probability - g.probability_oracle).abs().max(),
    largest_relative_probability_difference=relative(g.probability, g.probability_oracle),
    largest_misfit_difference=(g.misfit - g.misfit_oracle).abs().max(),
    largest_relative_misfit_difference=relative(g.misfit, g.misfit_oracle),
    oracle_misfits_zero=int((g.misfit_oracle == 0).sum()))
    for run, g in single.groupby("run", sort=False)]).to_csv(OUT / "oracle_single_trial_summary.csv", index=False)

# --- 6. One trial, the causes: from what seis was given to the original's own reading ---------
# Each step changes one thing. The sample drivers' mechanisms are those of their standard output (in full).
causes = []


def cause(step, run, build, x, y):
    causes.append(dict(step=step, run=run, build=build, **stats(x, y)))


exe = {"O3": V12["O3"] / "hash_seis"}
for run in ("2", "3"):
    n, c1 = file_control(run, n_trials=1)
    seis_default = seis_run(run, n_trials=1)
    assert rotations(seis_default, seis_engine(run)[0]).max() < 1e-6  # the study's seis, through its engine
    seis_v12 = seis_engine(run, V12_GRID)[0]
    for build in ("O3",):  # -O0 is not compared with seis (section 3)
        tables_seis = hash_seis(run, REFERENCE, n_trials=1)[0]
        tables_v12 = hash_seis(run, exe[build], n_trials=1)[0]
        own = driver_full(n, c1, bindir=V12[build])
        own_once = driver_full(n, c1, bindir=V12[build], once=True)
        cause("seis against hash_seis: seis's tables (as the study ran seis)", run, build, seis_default, tables_seis)
        cause("the tables: hash_seis with v1.2's against seis's", run, build, tables_v12, tables_seis)
        cause("seis against hash_seis: v1.2's tables", run, build, seis_v12, tables_v12)
        cause("the drivers' reading: the sample driver against hash_seis, v1.2's tables", run, build,
              own_once, tables_v12)
        cause("the repeated reading: the sample driver with both readings of SIP in 3150947 against with one", run,
              build, own, own_once)
        cause("everything: the sample driver against seis as the study ran it", run, build, own, seis_default)
pd.DataFrame(causes).to_csv(OUT / "oracle_causes.csv", index=False)

# --- 6b. The drivers' reading, replayed: each driver's own first trial -------------------------
# Each driver reads the phase file with one reading of each channel, as seis does.
# hash_driver2 prints its first trial's rays; the diagnostic copy of hash_driver3 (O3-rays) its rays and
# S/P ratios. Joined with the observations the study gave seis (by event, in order: both list the ones
# they use, polarities first), they replace the study's in hash_seis (v1.2's build, no model), written
# in full or with write_input's decimals; then one input at a time; then the drivers'
# geometry is computed from the files and traced by hash_seis in the vz file.
DEGRAD = 180 / 3.1415927  # the drivers' degrad
by_code = dict(tuple(stations.groupby("station")))
corrections_read = {}  # (station, channel) -> GET_COR's value: its FORMAT reads columns 13-19
for line in (root / "north3.statcor").read_text().splitlines():
    corrections_read[line[:4].strip(), line[6:9]] = (float(line[13:20]), float(line[12:19]))


def flat_earth(lat, lon, slat, slon):
    """The sample drivers' distance (m) and azimuth (hash_driver2.f, hash_driver3.f): 111.2 km per
    degree, the longitude difference scaled by the cosine of the event's latitude."""
    dx = (slon - lon) * 111.2 * np.cos(lat / DEGRAD)
    dy = (slat - lat) * 111.2
    return np.hypot(dx, dy) * 1000, (90 - np.arctan2(dy, dx) * DEGRAD) % 360


# The drivers' geometry in single precision, as they compute it (hash_driver2.f and hash_driver3.f): the
# epicentre from the phase file's degrees and minutes, the station's coordinates as GETSTAT_TRI reads them,
# and cos and atan2 from the C library the drivers link (single-precision arithmetic, no fused operations).
F32 = np.float32
LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
LIBM.cosf.restype, LIBM.cosf.argtypes = ctypes.c_float, [ctypes.c_float]
LIBM.atan2f.restype, LIBM.atan2f.argtypes = ctypes.c_float, [ctypes.c_float, ctypes.c_float]
DEGRAD32 = F32(180.0) / F32(3.1415927)  # degrad=180./3.1415927


def epicentre32(header):
    """A phase-file header's epicentre as the drivers read it (format 25 of hash_driver2.f, 125 of
    hash_driver3.f): qlat=real(ilatd)+(qlatm/60.0), qlon=-(real(ilond)+(qlonm/60.0))."""
    qlat = F32(int(header[17:19])) + F32(float(header[20:25])) / F32(60.0)
    qlon = -(F32(int(header[25:28])) + F32(float(header[29:34])) / F32(60.0))
    return (-qlat if header[19] == "S" else qlat), (-qlon if header[28] == "E" else qlon)


def flat_earth32(qlat, qlon, flat, flon):
    """The drivers' range (km) and azimuth in single precision."""
    aspect = F32(LIBM.cosf(qlat / DEGRAD32))
    dx = (flon - qlon) * F32(111.2) * aspect
    dy = (flat - qlat) * F32(111.2)
    qazi = F32(90.0) - F32(LIBM.atan2f(dy, dx)) * DEGRAD32
    return np.sqrt(dx * dx + dy * dy), (qazi + F32(360.0) if qazi < 0 else qazi)


EPICENTRES32 = {b[0].split()[-1]: epicentre32(b[0]) for b in blocks(root / "north2.phase")}


def angle_difference(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)


def station_rows(j):
    """For each observation of j: the row of scsn.stations with its code whose flat-earth azimuth is the
    driver's (and how far off, across the ray, in m), and how far (m) it is from the row seis used (the
    one whose WGS84 geodesic gives the study's distance and azimuth)."""
    out = []
    for r in j.itertuples():
        c = by_code[r.station]
        lat, lon = c.latitude.to_numpy(), c.longitude.to_numpy()
        fd, fa = flat_earth(r.latitude, r.longitude, lat, lon)
        i = int(angle_difference(fa, r.azimuth).argmin())
        gd, ga, _ = gps2dist_azimuth(np.full(len(c), r.latitude), np.full(len(c), r.longitude), lat, lon)
        mine = np.flatnonzero((angle_difference(ga, r.azimuth_seis) < 1e-6) & (np.abs(gd - r.distance_seis) < 1e-3))
        assert len(mine), (r.event_id, r.station)
        k = mine[0]
        offset = gps2dist_azimuth(lat[mine], lon[mine], np.full(len(mine), lat[i]), np.full(len(mine), lon[i]))[0]
        range32, azimuth32 = flat_earth32(*EPICENTRES32[r.event_id], F32(lat[i]), F32(lon[i]))
        out.append(dict(flat_distance=fd[i], flat_azimuth=fa[i], flat32_distance=float(range32) * 1000.0,
                        flat32_azimuth=float(azimuth32), flat32_azimuth_as_printed=bool(azimuth32 == F32(r.azimuth)),
                        row_residual=np.radians(angle_difference(fa[i], r.azimuth)) * fd[i],
                        station_offset=float(offset.min()), flat_distance_seis_row=fd[k], flat_azimuth_seis_row=fa[k]))
    return pd.DataFrame(out, index=j.index)


# Within the prints: hash_seis prints angles with two decimals, which moves a mechanism by at most 0.015
# degrees (three rotations of up to 0.005); the drivers print the probability and misfit with two decimals
# (0.005) and hash_seis with four (0.00005). The drivers' angles are single precision in full.
# hash_seis prints the planes' uncertainties with two decimals, the diagnostic drivers in full.
WITHIN_PRINT = dict(rotation=0.015, probability=0.00505, misfit=0.00505, uncertainty=0.0051)


PHASE_ORDER = [b[0].split()[-1] for b in blocks(root / "north2.phase")]  # the drivers' order of events


def stream_pattern(rot, sampled):
    """In the drivers' order of events: the first sampled event beyond the prints, and how the events
    before and from it compare. HASH draws every sampled event's subset from one stream (rand(0) in
    FOCALMC and FOCALAMP_MC) until it has 500 different mechanisms, so the number of draws depends on
    the event's number of acceptable mechanisms: a sampled event whose number differs can move the
    subsets of every later one, while the depth perturbations (RAN_NORM) are another stream and stay
    in step. The replays do not show the numbers themselves, which hash_seis prints only up to 500."""
    order = [e for e in PHASE_ORDER if e in rot.index]
    beyond = rot.loc[order] > WITHIN_PRINT["rotation"]
    s = pd.Series([e in sampled for e in order], index=order)
    first = next((e for e in order if beyond[e] and s[e]), None)
    if first is None:
        return dict(first_sampled_beyond_print=None)
    i = order.index(first)
    after = order[i:]
    return dict(first_sampled_beyond_print=first, position_of_it=i + 1, beyond_print_before_it=int(beyond.iloc[:i].sum()),
                sampled_before_it=int(s.iloc[:i].sum()), sampled_from_it=int(s[after].sum()),
                sampled_from_it_beyond_print=int((beyond & s)[after].sum()),
                not_sampled_from_it=int((~s)[after].sum()),
                not_sampled_from_it_beyond_print=int((beyond & ~s)[after].sum()),
                largest_rotation_before_it=float(rot.loc[order[:i]].max()) if i else None)


def against(label, run, x, own, rounded=None, n_trials=1, capped=True, **extra):
    """One replay: x against the driver's own solutions with as many trials. `sampled`: the events x
    sampled, from its own count of acceptable mechanisms: more than 500 for seis (capped=False);
    hash_seis prints at most 500 (min(nmax0, nf)), so 500 counts as sampled there (with exactly 500
    HASH draws nothing). With `rounded`, also each event's rotation from that replay's mechanism."""
    m = x.merge(own, on="event_id", suffixes=("", "_driver"))
    assert len(m) == len(own) == len(x), label
    rot = rotations(x, own)
    count = x.set_index("event_id").n_acceptable.astype(float)
    sampled = set(count.index[count >= 500] if capped else count.index[count > 500])
    replay_events.append(pd.DataFrame(dict(
        run=run, replay=label, n_trials=n_trials, event_id=rot.index, rotation=rot.to_numpy(),
        sampled=rot.index.isin(sampled),
        rotation_from_rounded=np.nan if rounded is None else rotations(x, rounded).loc[rot.index].to_numpy())))
    dp, dm = (m.probability - m.probability_driver).abs().max(), (m.misfit - m.misfit_driver).abs().max()
    both = [z.set_index("event_id").loc[rot.index] for z in (x, own)]
    du = float((uncertainty(both[0]) - uncertainty(both[1])).abs().max())
    same = int(((m.grade == m.grade_driver) & (m.n == m.n_driver) & (m.ratios == m.ratios_driver)).sum())
    replays.append(dict(run=run, replay=label, n_trials=n_trials, sampled_events=len(sampled),
                        **stats(x, own), above_0_01=int((rot > .01).sum()),
                        same_grades_and_counts=same, largest_probability_difference=float(dp),
                        largest_misfit_difference=float(dm), largest_uncertainty_difference=du, largest_rotation_not_sampled=float(
                            rot[~rot.index.isin(sampled)].max()),
                        within_print=bool(rot.max() <= WITHIN_PRINT["rotation"] and dp <= WITHIN_PRINT["probability"]
                                          and dm <= WITHIN_PRINT["misfit"] and du <= WITHIN_PRINT["uncertainty"]
                                          and same == len(m)),
                        **stream_pattern(rot, sampled), **extra))


reading_tables, replays, replay_events, replay_sets, controlled = [], [], [], {}, {}
for run in ("2", "3"):
    n, c1 = file_control(run, n_trials=1)
    rows, planes_driver, log = run_driver(n, c1, bindir=DIAGNOSTIC, once=True)
    # the diagnostic copy prints what the unmodified driver prints, every solution in full, with one trial
    # and (driver_diagnostic) thirty
    rows_unmodified, _, log_unmodified = run_driver(n, c1, once=True)
    unmodified = pd.DataFrame(exact_angles(rows_unmodified, log_unmodified))
    assert pd.DataFrame(exact_angles(rows, log))[unmodified.columns].equals(unmodified)
    own = preferred(exact_angles(rows, log))
    reading = driver_reading(log)
    _, _, traced, inputs = hash_seis(run, exe["O3"], n_trials=1)
    obs, ev = inputs.observations, inputs.events
    parts = []
    for k, e in enumerate(ev.event_id):
        d = reading[e]
        t = traced[traced.event_index == k].sort_values("observation")
        at = inputs.offsets[k] + t.observation.to_numpy()
        assert len(d) == len(t) and (d.polarity.to_numpy() == obs.polarity.to_numpy()[at]).all(), (run, e)
        parts.append(d.assign(event_id=e, observation=t.observation.to_numpy(), position=at,
                              latitude=ev.latitude.iat[k], longitude=ev.longitude.iat[k],
                              takeoff_seis=t.takeoff_hash.to_numpy()))
    j = pd.concat(parts, ignore_index=True)
    if "log_sp" not in j:
        j["log_sp"] = 0.0
    j["azimuth_seis"] = obs.azimuth.to_numpy()[j.position]
    j["distance_seis"] = obs.distance.to_numpy()[j.position]
    j["log_sp_seis"] = obs.log_sp.to_numpy()[j.position]
    j = j.join(station_rows(j))
    j["azimuth_difference"] = angle_difference(j.azimuth, j.azimuth_seis)
    j["takeoff_difference"] = (j.takeoff_hash - j.takeoff_seis).abs()
    j["log_sp_difference"] = j.log_sp - j.log_sp_seis
    if run == "3":  # the S/P ratios against the correction GET_COR reads (its FORMAT drops the 4th decimal)
        sp = j[j.polarity == 0].merge(a[["event_id", "station", "observed_channel", "channel", "correction"]],
                                      left_on=["event_id", "station", "channel"],
                                      right_on=["event_id", "station", "observed_channel"],
                                      suffixes=("", "_corrections"), validate="1:1")
        assert len(sp) == (j.polarity == 0).sum()
        read = np.array([corrections_read[x, c] for x, c in zip(sp.station, sp.channel_corrections)])
        assert np.array_equal(read[:, 0], sp.correction.to_numpy())  # the study's: the file's four decimals
        j.loc[j.polarity == 0, "correction_read_difference"] = (read[:, 0] - read[:, 1])
    reading_tables.append(j.drop(columns=["position", "latitude", "longitude"]).assign(run=run))

    def values(**cols):
        """One row per observation: the study's values, with `cols` (arrays over j's rows) at j's."""
        r = pd.DataFrame(dict(azimuth=obs.azimuth.to_numpy(), distance=obs.distance.to_numpy(),
                              log_sp=obs.log_sp.to_numpy()))
        if "takeoff_hash" in cols:
            r["takeoff_hash"] = 90.0  # observations hash_seis leaves out (beyond max_station_distance, emergent)
        for k, v in cols.items():
            r.loc[j.position.to_numpy(), k] = np.asarray(v, float)
        return r

    reading_cols = dict(azimuth=j.azimuth, takeoff_hash=j.takeoff_hash, log_sp=j.log_sp)
    full, planes_full, _, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**reading_cols), exact=True)
    against("hash_seis given the driver's reading, in full", run, full, own)
    rounded, planes_rounded, _, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**reading_cols))
    against("hash_seis given the driver's reading, with write_input's decimals", run, rounded, own)
    seis_given = seis_engine(run, rays=values(**reading_cols))[0]
    against("seis given the driver's reading", run, seis_given, own, capped=False,
            seis_against_hash_seis_median=float(rotations(seis_given, full).median()),
            seis_against_hash_seis_largest=float(rotations(seis_given, full).max()))
    if run == "2":
        replay_sets.update(driver=planes_driver, full=planes_full, rounded=planes_rounded, ids=ev.event_id.to_numpy(),
                           own=own, given_full=full, given_rounded=rounded)
    if run == "3":
        x = hash_seis(run, exe["O3"], n_trials=1, rays=values(azimuth=j.azimuth, takeoff_hash=j.takeoff_hash),
                      exact=True)[0]
        against("hash_seis given the driver's rays, the study's S/P ratios", run, x, own)
        x = hash_seis(run, exe["O3"], n_trials=1, rays=values(log_sp=j.log_sp), exact=True)[0]
        against("hash_seis given the driver's S/P ratios, its own rays (the vz file)", run, x, own)
    # the drivers' geometry, from the files: flat earth from the station row the driver used, traced by
    # hash_seis in the vz file (with the driver's S/P ratios); then from the rows seis used
    flat_rows = dict(azimuth=j.flat_azimuth, distance=j.flat_distance, log_sp=j.log_sp)
    x, _, traced_flat, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**flat_rows), exact=True)
    t = traced_flat.assign(position=inputs.offsets[traced_flat.event_index.to_numpy()] + traced_flat.observation)
    t = t.set_index("position").loc[j.position]
    reading_tables[-1]["takeoff_flat"] = t.takeoff_hash.to_numpy()
    against("hash_seis on the drivers' geometry: flat earth, the driver's station rows, the vz file", run, x, own,
            rounded=rounded, largest_takeoff_difference=float(np.abs(t.takeoff_hash.to_numpy() - j.takeoff_hash.to_numpy()).max()))
    x = hash_seis(run, exe["O3"], n_trials=1, exact=True,
                  rays=values(azimuth=j.flat_azimuth_seis_row, distance=j.flat_distance_seis_row, log_sp=j.log_sp))[0]
    against("hash_seis on flat earth from seis's station rows, the vz file", run, x, own, rounded=rounded)
    # the drivers' geometry in single precision, computed as they compute it (flat_earth32)
    rows32 = dict(azimuth=j.flat32_azimuth, distance=j.flat32_distance, log_sp=j.log_sp)
    as_printed = int(j.flat32_azimuth_as_printed.sum())
    x, _, traced32, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**rows32), exact=True)
    t = traced32.assign(position=inputs.offsets[traced32.event_index.to_numpy()] + traced32.observation)
    t = t.set_index("position").loc[j.position]
    against("hash_seis on the drivers' geometry in single precision, the vz file", run, x, own,
            azimuths_as_printed=f"{as_printed} of {len(j)}",
            largest_takeoff_difference=float(np.abs(t.takeoff_hash.to_numpy() - j.takeoff_hash.to_numpy()).max()))
    # thirty trials, as the story ran (and with all five models): the same geometry against the driver's
    # own thirty-trial solutions; both draw HASH's random numbers in the same order
    for run_m in (run, run + "_all"):
        controlled[run_m] = (  # section 6c: eight realizations of the drivers and of seis
            [driver_diagnostic(*file_control(run_m), shift=k, once=True) for k in SHIFTS],
            [seis_engine(run_m, V12_GRID, rays=values(**rows32), n_trials=30, seed=k)[0] for k in range(REALIZATIONS)])
        own30 = controlled[run_m][0][0]
        x = hash_seis(run_m, exe["O3"])[0]
        against("hash_seis on the study's geometry, the vz files", run_m, x, own30, n_trials=30)
        x = hash_seis(run_m, exe["O3"], exact=True, rays=values(**flat_rows))[0]
        against("hash_seis on the drivers' geometry: flat earth, the driver's station rows, the vz files", run_m, x,
                own30, n_trials=30)
        x = hash_seis(run_m, exe["O3"], exact=True, rays=values(
            azimuth=j.flat_azimuth_seis_row, distance=j.flat_distance_seis_row, log_sp=j.log_sp))[0]
        against("hash_seis on flat earth from seis's station rows, the vz files", run_m, x, own30, n_trials=30)
        x = hash_seis(run_m, exe["O3"], exact=True, rays=values(**rows32))[0]
        against("hash_seis on the drivers' geometry in single precision, the vz files", run_m, x, own30, n_trials=30,
                azimuths_as_printed=f"{as_printed} of {len(j)}")
        if run_m.endswith("_all"):
            # the shared stream, directly: single precision but for the sensitive event, in double precision
            mixed = {k: rows32[k].where(j.event_id.to_numpy() != SENSITIVE, flat_rows[k]) for k in rows32}
            x = hash_seis(run_m, exe["O3"], exact=True, rays=values(**mixed))[0]
            against(f"hash_seis on the drivers' geometry in single precision, {SENSITIVE} in double precision, "
                    "the vz files", run_m, x, own30, n_trials=30)
    # the shared stream: the same replay with the sensitive event left out of both inputs
    for run_m in (run, run + "_all"):
        own30 = driver_diagnostic(*file_control(run_m), drop=SENSITIVE, once=True)
        x = hash_seis(run_m, exe["O3"], exact=True, rays=values(**flat_rows), drop=SENSITIVE)[0]
        against(f"hash_seis on the drivers' geometry, the vz files, without {SENSITIVE}", run_m, x, own30,
                n_trials=30)
reading_tables = pd.concat(reading_tables, ignore_index=True)
pd.concat(replay_events, ignore_index=True).to_csv(OUT / "oracle_driver_replay_events.csv", index=False)
reading_tables.to_csv(OUT / "oracle_driver_rays.csv", index=False)
pd.DataFrame(replays).to_csv(OUT / "oracle_driver_replays.csv", index=False)

# --- 6c. The Monte-Carlo limits with the causes taken out -------------------------------------
# seis's legacy mode with v1.2's tables and the drivers' geometry (single precision, their station rows) and
# S/P ratios, against the drivers with one reading of each channel; in example 1, whose rays are the
# file's, only the second reading goes.
CONTROLLED = "sample drivers with one reading of SIP, seis with their geometry and S/P ratios and v1.2's tables"
controlled["1"] = ([driver_diagnostic(*file_control("1"), shift=k, once=True) for k in SHIFTS],
                   seis_reals["1"])
for run in FILE_RUNS:
    monte_carlo(run, CONTROLLED, *controlled[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_noise.csv", index=False)
pd.DataFrame(grades).to_csv(OUT / "oracle_grades.csv", index=False)
bias_causes = {}
for run in FILE_RUNS:
    as_is, taken_out = (mc_limits[x][run]["uncertainty bias"] for x in (ORIG, CONTROLLED))
    bias_causes[run] = dict(as_run=as_is, causes_taken_out=taken_out,
                            verdict="met as run" if as_is["met"] else "explained" if taken_out["met"] else "not explained")
# each event of each realization: from these every Monte-Carlo number can be computed again
VALUES = [*angles, "grade", "probability", "misfit", "rms_full", "aux_rms_full"]
pd.concat([r[["event_id", *VALUES]].assign(run=run, program=program, realization=k)
           for run in FILE_RUNS
           for program, rs in (("seis", seis_reals[run]), (LIKE, like[run]), (ORIG, originals_full[run, "O3"]),
                               ("controlled: sample drivers", controlled[run][0]),
                               ("controlled: seis", controlled[run][1]))
           if (run, program) != ("1", "controlled: seis")  # the same as seis
           for k, r in enumerate(rs)])[["run", "program", "realization", "event_id", *VALUES]].to_csv(
    OUT / "oracle_realization_events.csv", index=False, float_format="%.7g")

PRINT_STEP = 0.005  # both originals print the planes' angles with two decimals: rounding moves each by this


def tensors(planes):
    """Unit double-couple moment tensors (6 components) of planes: the same for either nodal plane."""
    s, d, r = (np.radians(planes[k].to_numpy(float))[:, None] for k in ("strike", "dip", "rake"))
    n = np.hstack([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])  # north, east, down
    u = np.hstack([np.cos(r) * np.cos(s) + np.sin(r) * np.cos(d) * np.sin(s),
                   np.cos(r) * np.sin(s) - np.sin(r) * np.cos(d) * np.cos(s), -np.sin(r) * np.sin(d)])
    m = n[:, :, None] * u[:, None, :] + u[:, :, None] * n[:, None, :]
    return m[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def rounding_bound(planes):
    """The largest change of a tensor component when every angle moves by PRINT_STEP (to first
    order the largest change in the box of moves is at a corner)."""
    base, worst = tensors(planes), 0.0
    for signs in itertools.product((-1, 1), repeat=3):
        moved = planes.copy()
        for k, sign in zip(angles, signs):
            moved[k] = moved[k] + sign * PRINT_STEP
        worst = max(worst, float(np.abs(tensors(moved) - base).max()))
    return worst


def matched(sa, sb, tol):
    """The number of mechanisms of sa paired one to one with a mechanism of sb within tol (largest
    component difference); the pairing minimises the summed difference."""
    if not len(sa) or not len(sb):
        return 0
    d = np.abs(sa[:, None, :] - sb[None, :, :]).max(-1)
    i, j = linear_sum_assignment(d)
    return int((d[i, j] < tol).sum())


def nearest_distinct(t):
    """The smallest largest-component difference between two mechanisms of one set."""
    if len(t) < 2:
        return np.inf
    d = np.abs(t[:, None, :] - t[None, :, :]).max(-1)
    return float(d[~np.eye(len(t), dtype=bool)].min())


# --- 7. One trial, inside the search: the number of acceptable mechanisms, and the rays ---------
# (seis returns no acceptable mechanisms, only their number)
takeoff_difference = {}
for run in ("2", "3"):
    mine, (_, _, theirs, inputs) = seis_engine(run)[1], hash_seis(run, n_trials=1)
    j = mine.merge(theirs, on=["event_index", "observation"], how="outer", suffixes=("", "_oracle"), indicator=True)
    assert (j._merge == "both").all() and np.allclose(j.azimuth, j.azimuth_oracle, rtol=0, atol=6e-4), run
    largest = (j.takeoff_hash - j.takeoff_hash_oracle).abs().groupby(j.event_index).max()
    takeoff_difference |= {(run, inputs.events.event_id.iat[k]): v for k, v in largest.items()}
inside = single[["run", "event_id", "n_acceptable", "n_acceptable_oracle"]].assign(
    sampled=single.n_acceptable > 500,  # by seis
    same_number=single.n_acceptable == single.n_acceptable_oracle,
    rotation=single.rotation, probability_difference=(single.probability - single.probability_oracle).abs(),
    largest_takeoff_difference=[takeoff_difference.get(k, np.nan) for k in zip(single.run, single.event_id)])
inside = inside.astype({"same_number": object})
# not known where hash_driver1 does not print the number, and where hash_seis prints 500, the most it can
inside.loc[(inside.run == DRIVER1) | (inside.n_acceptable_oracle >= 500), "same_number"] = np.nan
inside.to_csv(OUT / "oracle_single_trial_sets.csv", index=False)

# hash_driver2's own sets of acceptable mechanisms against hash_seis's given its reading, in full and with
# write_input's decimals, compared as double-couple moment tensors, matched one to one. Both print
# rounded angles (two bounds): three bounds leave a margin.
tol = 3 * rounding_bound(pd.concat([*replay_sets["driver"].values(), replay_sets["full"], replay_sets["rounded"]]))
closest = min(nearest_distinct(tensors(x)) for x in replay_sets["driver"].values())
ray_events = []
rr = reading_tables[reading_tables.run == "2"]
rot_full = rotations(replay_sets["given_full"], replay_sets["own"])
rot_rounded = rotations(replay_sets["given_rounded"], replay_sets["own"])
for k, e in enumerate(replay_sets["ids"]):
    sd = tensors(replay_sets["driver"][str(e)])
    sf = tensors(replay_sets["full"][replay_sets["full"].event_index == k])
    sr = tensors(replay_sets["rounded"][replay_sets["rounded"].event_index == k])
    ray_events.append(dict(event_id=e, acceptable_driver=len(sd), acceptable_full=len(sf), common_full=matched(sd, sf, tol),
                           acceptable_rounded=len(sr), common_rounded=matched(sd, sr, tol),
                           rotation_full=rot_full.loc[e], rotation_rounded=rot_rounded.loc[e],
                           largest_azimuth_difference=rr.azimuth_difference[rr.event_id == e].max(),
                           largest_takeoff_difference=rr.takeoff_difference[rr.event_id == e].max()))
ray_events = pd.DataFrame(ray_events)
ray_events.to_csv(OUT / "oracle_driver_rays_events.csv", index=False)

# --- 8. The optimisation level: -O0 against -O3, and where example 3's difference sits ---------
compiler = []
for run in FILE_RUNS:
    x, y = originals[run, "O3"][0], originals[run, "O0"][0]
    compiler.append(dict(run=run, program=f"hash_driver{run[0]}, v1.2", trials=30, against="-O3",
                         identical_printed_fields=int(same_printed(y, x).sum()),
                         **stats(originals_full[run, "O0"][0], originals_full[run, "O3"][0])))
for run in like_O0:
    compiler.append(dict(run=run, program="hash_seis, seis's tables", trials=30, against="-O3",
                         identical_printed_fields=np.nan, **stats(like_O0[run], like[run][0])))
for run in ("2", "3"):
    compiler.append(dict(run=run, program="hash_seis, seis's tables", trials=1, against="-O3",
                         identical_printed_fields=np.nan,
                         **stats(hash_seis(run, SEIS_TABLES_O0, n_trials=1)[0], single_oracle[run])))
for run in ("3", "3_all"):
    for build in ("O3-fmamp-O0", "O3-init-zero"):
        rows, _, log = run_driver(*file_control(run), bindir=BUILD / "v1.2" / build)
        z, zf = preferred(rows), preferred(exact_angles(rows, log))
        for o in ("O3", "O0"):
            compiler.append(dict(run=run, program=f"hash_driver3, v1.2, {build}", trials=30, against=f"-{o}",
                                 identical_printed_fields=int(same_printed(z, originals[run, o][0]).sum()),
                                 **stats(zf, originals_full[run, o][0])))
pd.DataFrame(compiler).to_csv(OUT / "oracle_compiler.csv", index=False)

# --- The tolerances, observed values and verdicts --------------------------------------------
one_trial = {}
for run, g in single.groupby("run", sort=False):
    sets = inside[inside.run == run].set_index("event_id").loc[g.event_id]
    unsampled = ~sets.sampled.to_numpy()
    gp = (g.probability - g.probability_oracle).abs().to_numpy()
    rot = g.rotation.to_numpy()
    counts_same = ((g.grade == g.grade_oracle) & (g.n == g.n_oracle) & (g.ratios == g.ratios_oracle))
    # example 1: 0.005, the rounding of hash_driver1's printed probability (two decimals), stricter than the test
    limit = .005 if run[0] == "1" else .01
    entry = {
        "median rotation, degrees": dict(tolerance="below 0.02", observed=float(np.median(rot)),
                                         met=bool(np.median(rot) < .02)),
        "events above 0.1 degree": dict(tolerance=5, observed=int((rot > .1).sum()), met=bool((rot > .1).sum() <= 5)),
        "events above 0.1 degree, not sampled": dict(tolerance=5, observed=int((rot[unsampled] > .1).sum()),
                                                     met=bool((rot[unsampled] > .1).sum() <= 5)),
        "events at 5 degrees or more": dict(tolerance=0, observed=int((rot >= 5).sum()), met=bool((rot >= 5).sum() == 0)),
        # the test's limit: 0.01, or 0.04 where seis has more than 500 acceptable mechanisms (sampled)
        "largest probability difference, sampled": dict(
            tolerance=.04, observed=float(gp[~unsampled].max()) if (~unsampled).any() else None,
            met=bool(gp[~unsampled].max() <= .04) if (~unsampled).any() else True),
        "largest probability difference, not sampled": dict(
            tolerance=limit, observed=float(gp[unsampled].max()), met=bool(gp[unsampled].max() <= limit)),
        "same grades, polarity and S/P counts": dict(tolerance="all", observed=int(counts_same.sum()),
                                                     met=bool(counts_same.all()))}
    if run != DRIVER1:  # which does not print it
        entry["same azimuthal gaps"] = dict(tolerance="all", observed=int((g.gap == g.gap_oracle).sum()),
                                            met=bool((g.gap == g.gap_oracle).all()))
        if run != "1":
            entry["same azimuthal gaps, the original's input in full"] = dict(
                tolerance="all", observed=int((g.gap == g.gap_oracle_input_in_full).sum()),
                met=bool((g.gap == g.gap_oracle_input_in_full).all()))
    one_trial[run] = entry
save("oracle_tolerances", {
    "source": "adapted from seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis e56d6aa2): the "
              "one-trial limits of tests/oracle_tests/test_hash.py (here 0.005 for the probabilities of the "
              "events of example 1 that are not sampled, and no allowance for S/P ratios) and the "
              "Monte-Carlo limits of diff_mc.rs (here over eight realizations of each program, not two)",
    "uncertainty_bias": {"rule": "fixed before the first run with the causes taken out: a missed limit is explained "
                                 "if the bias, over as many realizations, then lies within the limit made from them",
                         **bias_causes},
    "one_trial": one_trial,
    "monte_carlo": {"note": "like for like: hash_seis on seis's inputs. "
                            "The -O0 builds are not compared with seis: at -O0 HASH v1.2's FOCALAMP_MC ignores the "
                            "S/P ratios after the first event (seis's vendor/README.md)", **mc_limits},
    "acceptable_sets": dict(print_step_degrees=PRINT_STEP, rounding_bound=tol / 3, tolerance=tol,
                            nearest_distinct_mechanisms=closest),
    "drivers_reading": {
        "note": "hash_seis (v1.2's build, -O3) given each sample driver's own first-trial reading in full, against "
                "the driver with one trial: the same within the prints (hash_seis prints angles with two decimals, "
                "the drivers probabilities and misfits with two); results/oracle_driver_replays.csv",
        **{run: {k: dict(tolerance=WITHIN_PRINT[t], observed=float(r[o]), met=bool(r[o] <= WITHIN_PRINT[t]))
                 for k, t, o in (("largest rotation, degrees", "rotation", "largest_rotation"),
                                 ("largest uncertainty difference, degrees", "uncertainty", "largest_uncertainty_difference"),
                                 ("largest probability difference", "probability", "largest_probability_difference"),
                                 ("largest misfit difference", "misfit", "largest_misfit_difference"))}
                | {"same grades, polarity and S/P counts": dict(tolerance=24, observed=int(r.same_grades_and_counts),
                                                                met=bool(r.same_grades_and_counts == 24))}
            for run, r in pd.DataFrame(replays).query("replay == \"hash_seis given the driver's reading, in full\"")
                                                .set_index("run").iterrows()}}})
save("oracle_inputs", dict(
    realizations=REALIZATIONS, shifts=SHIFTS, seeds=list(range(REALIZATIONS)),
    compiler=(BUILD / "compiler.txt").read_text().strip(),
    builds={"v1.2": "HASH v1.2's sources as seis vendors them, with vel.inc (takeoff tables 0-39 km deep in 3 km "
                    "steps, 0-200 km in distance) and param.inc (npick0 500) put back to v1.2's values; rot.inc, "
                    "the third include file seis changed, keeps seis's dang0 2.0 (ncoor 472410), because seis does "
                    "not record v1.2's choice",
            "v1.2-rot5": "the v1.2 build with rot.inc's dang0 5.0 (ncoor 31032), the examples' grid spacing: its "
                         "drivers print the same as the v1.2 build (rot5_identical_printed)",
            "seis's": "hash_seis with seis's include files: tables 0-100 km deep and 0-300 km in distance in 2 km "
                      "steps, npick0 1000 (seis's vendor/README.md, 'Modifications')"},
    programs={"original as distributed": "hash_driver1 to 3, v1.2, -O3 and -O0, on the files",
              "like for like": "hash_seis with seis's tables (SEIS_BIN_DIR, -O3), and hash_driver1 for example 1 with "
                               "one trial; build/hash/seis/O0 only against -O3 (section 8)"},
    rot5_identical_printed=rot5))
