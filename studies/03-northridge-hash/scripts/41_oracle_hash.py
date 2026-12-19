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
  it) and at -O0;
- v1.2/O3-flags: the v1.2 sample drivers and hash_seis at -O3 with the per-file flags seis PR #47 added
  later, checked to print the same as the builds without them (pr47_flags).

The comparisons:

1. The original as distributed: the v1.2 sample drivers on the story's files (the control files,
   the phase, amplitude and station files, the vz.* profiles), against seis as the study ran it
   and against the bundled outputs.
2. Like for like: hash_seis with seis's tables on what the study gave seis (the observations, the
   layered models seis.io made of the vz.* files, the settings); seis's default tables are seis's
   build's (PORTING.md, deviation 11). Example 1 goes to hash_driver1, which reads the same
   measured rays (no tables, no model).
3. The causes between the two, with one trial (nothing random but the subsets of events with more
   than 500 acceptable mechanisms): the tables, the model, the drivers' reading of the files and the
   optimisation level. The drivers' reading is replayed: hash_driver2 prints its first trial's rays,
   and a diagnostic copy of hash_driver3 (build/hash/v1.2/O3-rays) its rays and S/P ratios; then the
   drivers' flat-earth geometry, in double precision and in single precision as they compute it, with
   one trial and with 30, and with 30 also without the event 3153955 and with only its geometry in
   double precision, whose pattern is consistent with HASH's shared random stream.

The sample drivers' angles are those they print in full on their standard output, except against the
bundled outputs and between builds, where both sides are their mechanism files (whole degrees).

The -O0 builds are compared with -O3 and with the bundled outputs, never with seis: at -O0 (gfortran
15.3, x86-64) HASH v1.2's FOCALAMP_MC reads a stale step of its S/P tables after its first call and
ignores the S/P ratios of every later event (seis PR #47).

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
from seis.core.geo import gps2dist_azimuth
from seis.core.tables import EventTables
from seis.source.hash import DEFAULTS
from seis.source.hash._catalog import collect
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
PR47 = BUILD / "v1.2" / "O3-flags"  # -O3 with seis PR #47's per-file flags (40_build_hash_drivers.sh)
SENSITIVE = "3153955"  # where the five-model replays start to differ (section 6b); no other event was tried
V12_GRID = dict(max_depth=39000.0, depth_step=3000.0, max_distance=200000.0, distance_step=2000.0)
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hash_seis): seis's scripts/build_reference.sh")
REFERENCE = Path(os.environ["SEIS_BIN_DIR"]) / "hash_seis"  # seis's tables, -O3
SEIS_TABLES_O0 = BUILD / "seis" / "O0" / "hash_seis"
needed = [V12[o] / f"hash_driver{n}" for o in V12 for n in (1, 2, 3)] + [V12["O3"] / "hash_seis", SEIS_TABLES_O0]
needed += [BUILD / "v1.2-rot5" / "O3" / f"hash_driver{n}" for n in (1, 2, 3)]
needed += [BUILD / "v1.2" / b / "hash_driver3" for b in ("O3-fmamp-O0", "O3-init-zero")]
needed += [PR47 / p for p in ("hash_driver1", "hash_driver2", "hash_driver3", "hash_seis")]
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
options = dict(n_trials=30, grid_spacing=5, max_mechanisms=500, bad_fraction=.1,
               cutoff_angle=45, min_multiple_probability=.25, legacy_hash_v12=True)
rev = hash.io.read_reversals(root / "scsn.reverse")
events1, raw = hash.io.read_fpfit_phase(root / "north1.phase")
p = hash.io.apply_reversals(raw, events1, rev)
p = p[p.polarity.isin(["positive", "negative"]) & (p.weight <= 1)]
counts = p.groupby("event_id", sort=False).size().reindex(events1.event_id)
events, raw = hash.io.read_scedc_phase(root / "north2.phase")
fixed = hash.io.apply_reversals(raw, events, rev)
cat = sio.read_events(root / "north2.phase")
cat.picks["polarity"] = cat.picks.resource_id.map(fixed.set_index("resource_id").polarity)
stations = hash.io.read_stations(root / "scsn.stations")
amp = hash.io.read_amplitudes(root / "north3.amp")
cor = hash.io.read_corrections(root / "north3.statcor")
amp["observed_channel"] = amp.channel
alias = amp.station.isin(["NHL", "GRH", "SMF", "SYL"]) & amp.channel.str.startswith("E")
amp.loc[alias, "channel"] = "V" + amp.loc[alias, "channel"].str[1:]
a = amp[amp.event_id.isin(events.event_id)].merge(cor.drop(columns="network"), on=["station", "channel"], validate="m:1")
a = a[(a.p_amplitude.abs() >= 3 * a.p_noise) & (a.s_amplitude >= 3 * a.s_noise) & (a.p_amplitude != 0)].copy()
a["sp_ratio"] = a.s_amplitude / a.p_amplitude.abs() * 10 ** (-a.correction)
models = {f: sio.read_velocity_model(root / f, vp_vs=1.73) for f in models_all}


def catalog_kwargs(run):
    """The keywords scripts/01_mechanisms.py gives focal_mechanisms for `run`."""
    kwargs = dict(max_distance=120000)
    if run[0] == "3":
        kwargs = dict(sp_ratios=a, min_observations=0, sp_noise=.3, max_distance=1000000)
    if run == "3_open":
        kwargs.update(max_azimuthal_gap=360, max_takeoff_gap=180)
    use = models_all if run.endswith("_all") else story_models
    return [models[f] for f in use], kwargs


def model_files(run):
    return models_all if run.endswith("_all") else story_models


def preferred(rows):
    """One row per event: its most probable solution (as the study picks them)."""
    df = pd.DataFrame(rows)
    return df.sort_values("probability", ascending=False, kind="stable").drop_duplicates("event_id")


def from_catalog(result):
    fm = result.focal_mechanisms
    fm = fm[fm.preferred]
    rows = []
    for f in fm.itertuples():
        comment = str(f.comments)
        match = re.search(r"S/P ratios (\d+)", comment)
        rms = re.search(r"fault plane uncertainty (\d+) deg", comment)  # HASH's RMS angles, whole degrees
        aux = re.search(r"auxiliary plane uncertainty (\d+) deg", comment)
        rows.append(dict(event_id=f.event_id, grade=f.quality, n=f.station_polarity_count,
                         ratios=int(match[1]) if match else 0, misfit=f.misfit,
                         probability=f.probability, strike=f.strike_1, dip=f.dip_1, rake=f.rake_1,
                         rms_angle=int(rms[1]) if rms else np.nan, aux_rms_angle=int(aux[1]) if aux else np.nan,
                         n_acceptable=getattr(f, "n_acceptable", np.nan)))
    return preferred(rows)


def arrays_rows(r, ids, ratios=True):
    """seis's preferred solutions from focal_mechanisms_arrays' result `r` (events `ids`)."""
    return preferred([dict(event_id=ids[i], grade=str(r["solution_quality"][j]), n=r["n_polarities"][i],
                           ratios=r["n_sp_ratios"][i] if ratios else 0, misfit=r["misfit_fraction"][j],
                           rms_angle=round(r["fault_plane_uncertainty"][j]),
                           aux_rms_angle=round(r["aux_plane_uncertainty"][j]), n_acceptable=r["n_acceptable"][i],
                           **{k: r[k][j] for k in ("strike", "dip", "rake", "probability")})
                      for j, i in enumerate(r["solution_event"])])


def seis_run(run, n_trials=30, seed=0):
    """seis's preferred mechanisms of `run`, as scripts/01_mechanisms.py runs them."""
    opts = dict(options, n_trials=n_trials, seed=seed)
    if run == "1":
        r = hash.focal_mechanisms_arrays(
            p.azimuth.to_numpy() % 360, p.epicentral_distance.to_numpy(),
            p.polarity.map({"positive": 1, "negative": -1}).to_numpy(int), p.onset.eq("impulsive").to_numpy(),
            np.r_[0, counts.cumsum()], takeoff=p.takeoff.to_numpy(),
            azimuth_sigma=p.azimuth_uncertainty.fillna(0).to_numpy(),
            takeoff_sigma=p.takeoff_uncertainty.fillna(0).to_numpy(),
            event_id=events1.event_id.to_numpy(), max_output=300, max_distance=120000, **opts)
        return arrays_rows(r, events1.event_id.to_numpy(), ratios=False)
    use, kwargs = catalog_kwargs(run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(hash.focal_mechanisms(cat, stations, use, **opts, **kwargs))


def seis_tables(run, grid=None, profile=False, n_trials=1, seed=0):
    """seis on the observations of `run` (2 or 3) with other takeoff tables: TakeoffTable's keywords
    `grid` (None: seis's defaults) and, with `profile`, traced in the model files' own profile
    (hash.io.read_velocity) instead of seis.io's layers. Returns the preferred solutions and the raw
    result (acceptable mechanisms and rays) with the inputs."""
    use, kwargs = catalog_kwargs(run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrays = hash.focal_mechanism_inputs(cat, stations, use, sp_ratios=kwargs.get("sp_ratios"),
                                             max_distance=kwargs["max_distance"])
    if profile:
        v = [hash.io.read_velocity(root / f) for f in model_files(run)]
        tables = [hash.TakeoffTable(x.depth.to_numpy(float), x.vp.to_numpy(float), **(grid or {})) for x in v]
    else:
        tables = [hash.takeoff_table(m, **(grid or {})) for m in use]
    r = hash.focal_mechanisms_arrays(**dict(arrays, tables=tables), **dict(options, n_trials=n_trials, seed=seed),
                                     max_output=500, max_distance=kwargs["max_distance"],
                                     min_observations=kwargs.get("min_observations", 8))
    return arrays_rows(r, arrays["event_id"]), r, arrays


def reordered(order):
    """The catalog with its events in `order` (positions); every table else unchanged."""
    tables = cat.as_dict()
    tables["events"] = tables["events"].iloc[order].reset_index(drop=True)
    return EventTables(**tables)


def oracle_catalog(run):
    """hash_seis (SEIS_BIN_DIR) on the catalog inputs seis received, as seis's oracle tests run it."""
    use, kwargs = catalog_kwargs(run)
    opts = {k: v for k, v in options.items() if k not in ("max_mechanisms", "legacy_hash_v12")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(original(cat, stations, use, **opts, **kwargs))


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


def hash_seis(run, binary=REFERENCE, n_trials=30, shift=0, profile=False, rays=None, exact=False, drop=None,
              keep_output=None):
    """hash_seis (`binary`) on the observations seis received for `run`, events cyclically shifted by
    `shift`, as seis.test.reference.hash runs it (its _run, written out to choose the program and
    the model files and to keep what it prints): the layered models seis was given, or with
    `profile` the model files themselves. `rays` (one row per observation) replaces any of the
    observations' azimuth, distance (m), takeoff angle (takeoff_hash, from the upward vertical; then no
    model is used) and log10 S/P ratio (log_sp), written with write_input's decimals or, with `exact`,
    in full. `drop` leaves that event out (after `rays` are placed). Returns the preferred solutions,
    the acceptable planes, the first trial's rays and the inputs; `keep_output`, a dict, receives the
    program's output file and standard output as they are."""
    use, kwargs = catalog_kwargs(run)
    sp = kwargs.get("sp_ratios")
    order = np.roll(np.arange(len(cat.events)), -shift)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = collect(reordered(order), stations, True, sp_ratios=sp,
                         takeoff_uncertainty=DEFAULTS["takeoff_uncertainty"], bottom=100000.0)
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
        write_input(Path(wd, "hash.inp"), inputs, azimuth_uncertainty=DEFAULTS["azimuth_uncertainty"],
                    depth_uncertainty=DEFAULTS["depth_uncertainty"])
        if exact:
            in_full(Path(wd, "hash.inp"), rays)
        files = []
        for k, (model, name) in enumerate(zip(use, model_files(run))):
            if given:
                break
            files.append(f"vz{k + 1}.txt")
            if profile:
                shutil.copy(root / name, Path(wd, files[-1]))
            else:
                _velocity_file(Path(wd, files[-1]), model)
        gaps = f"{kwargs.get('max_azimuthal_gap', 90)} {kwargs.get('max_takeoff_gap', 60)}"
        line = (f"{kwargs.get('min_observations', 8)} {gaps} {options['grid_spacing']} {n_trials} 500 "
                f"{options['bad_fraction']} {kwargs['max_distance'] / 1000.0} 45 0.25")
        stdin = ["hash.inp", "hash.out", line, f"{int(sp is not None)} 0.3", str(int(bool(files)))]
        stdin += [str(len(files)), *files] if files else []
        proc = subprocess.run([str(binary)], input=("\n".join(stdin) + "\n").encode(), cwd=wd, capture_output=True,
                              timeout=600)  # bytes: keep_output compares the standard output as it is
        if proc.returncode or not Path(wd, "hash.out").exists():
            raise RuntimeError(f"{binary} failed: {proc.stderr[-500:].decode(errors='replace')}")
        mechs, planes, obs = read_output(Path(wd, "hash.out"))
        if keep_output is not None:
            keep_output.update(output=Path(wd, "hash.out").read_bytes(), stdout=proc.stdout)
    ids = inputs.events.event_id.to_numpy()
    rows = [dict(event_id=ids[m.index], grade=m.quality, n=m.n_polarities, ratios=m.n_sp_ratios, misfit=m.misfit,
                 probability=m.probability, strike=m.strike, dip=m.dip, rake=m.rake,
                 rms_angle=int(f"{m.fault_plane_uncertainty:.0f}"), aux_rms_angle=int(f"{m.aux_plane_uncertainty:.0f}"),
                 n_acceptable=m.n_acceptable)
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


def run_driver(n, control, shift=0, bindir=V12["O3"], drop=None):
    """Run hash_driver<n> of `bindir` with the control lines in a fresh folder holding the example
    files; with `shift`, the events of the phase file are cyclically shifted, so the random stream
    gives each event other numbers (hash_driver3 reopens the amplitude file for each event, so its
    order does not matter); `drop` leaves that event out of the phase file. Returns the solutions
    (multiples included), the acceptable planes (drivers 1 and 2) and what it printed."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in root.iterdir():
            if f.is_file():
                shutil.copy(f, tmp)
        if shift or drop is not None:
            phase = "north1.phase" if n == 1 else "north2.phase"
            b = [x for x in blocks(root / phase) if x[0].split()[-1] != drop]
            assert drop is None or len(b) == len(blocks(root / phase)) - 1
            Path(tmp, phase).write_text("".join("".join(x) for x in b[shift:] + b[:shift]))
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


def driver_full(n, control, shift=0, bindir=V12["O3"], drop=None):
    """A sample driver's preferred solutions with the angles of its standard output (in full)."""
    rows, _, log = run_driver(n, control, shift, bindir, drop)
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
    precision) instead of the whole degrees (NINT) of its mechanism file."""
    mech = {(m[1], int(m[2])): [float(v) for v in m.group(3, 4, 5)]
            for m in re.finditer(r"cid =\s+(\d+)\s+(\d+)\s+mech =\s+(\S+)\s+(\S+)\s+(\S+)", stdout)}
    out, seen = [], {}
    for r in rows:
        seen[r["event_id"]] = seen.get(r["event_id"], 0) + 1
        sdr = mech.pop((r["event_id"], seen[r["event_id"]]))
        assert all(abs(v - r[k]) <= .5 for v, k in zip(sdr, angles)), r["event_id"]  # the file's NINT
        out.append(dict(r, **dict(zip(angles, sdr))))
    assert not mech
    return out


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
seis_reals = {run: [as_run[run]] + [seis_run(run, seed=k) for k in range(1, REALIZATIONS)] for run in RUNS}
# every origin lies inside v1.2's tables (0 to 39 km), so no run here leaves them
assert events.depth.max() < V12_GRID["max_depth"]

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
            reals_full.append(preferred(exact_angles(rows, log)))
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
    if run == "1":
        like[run] = originals_full["1", "O3"]  # hash_driver1: the same measured rays
        continue
    like[run] = [hash_seis(run, shift=k)[0] for k in SHIFTS]
    both = oracle_catalog(run).merge(like[run][0], on="event_id", suffixes=("", "_d"))  # as seis's tests run it
    assert len(both) == 24 and all((both[k] == both[k + "_d"]).all() for k in KEEP[1:]), run
# hash_seis built with -O0, for section 8 only: at -O0 HASH v1.2's FOCALAMP_MC reads a stale step of its S/P
# tables after its first call (seis PR #47), so the -O0 builds are not compared with seis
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
                df[f"seis_{tag}"] = df.event_id.map(rotations(s, originals_full[run, build][0]))
    df.to_csv(OUT / f"oracle_example{run}.csv", index=False)
    med, tail = (10, 25) if run == "1" else (15, 35)
    summary.append(dict(
        run=run, program="hash_driver1, v1.2" if run == "1" else "hash_seis, seis's tables", solutions=len(o),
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
            identical_printed_O0_O3=int(same_printed(o, originals[run, "O3"][0]).sum()),
            trial_depths_outside_table=outside[run, build], rot5_identical=rot5[run] if build == "O3" else np.nan))
pd.DataFrame(original_rows).to_csv(OUT / "oracle_original.csv", index=False)
pd.DataFrame([dict(run=run, build=build, **r) for (run, build), rows in first_rows.items() for r in rows]).to_csv(
    OUT / "oracle_original_solutions.csv", index=False)  # multiples included

# --- 4. Monte-Carlo noise: eight realizations of each program --------------------------------
# With seis's diff_mc.rs's statistics (PORTING.md, "Differential tests and tolerances"): its median (the
# upper middle value), the uncertainty as the mean of the two planes' RMS angles, its standard error of
# the bias. diff_mc.rs compares two realizations of each program (one oracle-oracle pair, two
# seis-oracle pairs); here eight: each statistic per pair, averaged over the pairs. The uncertainties
# are in whole degrees on both sides, as the drivers print them and the catalog records them.
noise, grades, mc_limits = [], [], {}


def upper_median(v):
    """diff_mc.rs's median: the value at rank floor(n / 2) of the sorted values (the upper middle)."""
    v = np.sort(np.asarray(v, float))
    return float(v[min(int(len(v) * .5), len(v) - 1)])


def uncertainty(r):
    """diff_mc.rs's uncertainty of a solution: the mean of its two planes' RMS angles."""
    return (r.rms_angle + r.aux_rms_angle) / 2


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


# Like for like: hash_seis for the modelled rays; example 1's like-for-like oracle is hash_driver1, which is
# also the original as distributed, so it is recorded once, under the sample drivers.
LIKE, ORIG = "hash_seis, seis's tables, -O3", "sample drivers, v1.2, -O3"
for run in RUNS:
    if run == "3_open":
        continue  # identical to 3 on both sides (no event has a gap beyond the limits)
    if run != "1":
        monte_carlo(run, LIKE, like[run], seis_reals[run])
    monte_carlo(run, ORIG, originals_full[run, "O3"], seis_reals[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_noise.csv", index=False)
pd.DataFrame(grades).to_csv(OUT / "oracle_grades.csv", index=False)

# --- 5. One trial, like for like: nothing random (2_all and 3_all use only their first model) ---
single, single_oracle = [], {}
for run in ("1", "2", "3"):
    s = seis_run(run, n_trials=1)
    o = driver_full(1, control(1, n_trials=1)) if run == "1" else hash_seis(run, n_trials=1)[0]
    single_oracle[run] = o
    df = joined(s, o, "oracle")
    df["rotation"] = df.event_id.map(rotations(s, o))
    df.insert(0, "run", run)
    single.append(df)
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
    seis_default = seis_tables(run)[0]
    assert rotations(seis_default, seis_run(run, n_trials=1)).max() < 1e-6  # the study's seis, through the arrays
    seis_v12 = seis_tables(run, V12_GRID)[0]
    seis_profile = seis_tables(run, V12_GRID, profile=True)[0]
    for build in ("O3",):  # -O0 is not compared with seis (section 3)
        tables_seis = hash_seis(run, REFERENCE, n_trials=1)[0]
        tables_v12 = hash_seis(run, exe[build], n_trials=1)[0]
        profile = hash_seis(run, exe[build], n_trials=1, profile=True)[0]
        own = driver_full(n, c1, bindir=V12[build])
        cause("seis against hash_seis: seis's tables, the layers (as the study ran seis)", run, build,
              seis_default, tables_seis)
        cause("the tables: hash_seis with v1.2's against seis's, the layers", run, build, tables_v12, tables_seis)
        cause("seis against hash_seis: v1.2's tables, the layers", run, build, seis_v12, tables_v12)
        cause("the model: hash_seis with the vz file against the layers, v1.2's tables", run, build, profile,
              tables_v12)
        cause("seis against hash_seis: v1.2's tables, the vz file", run, build, seis_profile, profile)
        cause("the drivers' reading: the sample driver against hash_seis, v1.2's tables, the vz file", run, build,
              own, profile)
        cause("everything: the sample driver against seis as the study ran it", run, build, own, seis_default)
pd.DataFrame(causes).to_csv(OUT / "oracle_causes.csv", index=False)

# --- 6b. The drivers' reading, replayed: each driver's own first trial -------------------------
# hash_driver2 prints its first trial's rays; the diagnostic copy of hash_driver3 (O3-rays) its rays and
# S/P ratios. Joined with the observations the study gave seis (by event, in order: both list the ones
# they use, polarities first), they replace the study's in hash_seis (v1.2's build, no model), written
# in full or with write_input's decimals, and in seis; then one input at a time; then the drivers'
# geometry is computed from the files and traced by hash_seis in the vz file.
RAYS3 = BUILD / "v1.2" / "O3-rays"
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
WITHIN_PRINT = dict(rotation=0.015, probability=0.00505, misfit=0.00505)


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
    same = int(((m.grade == m.grade_driver) & (m.n == m.n_driver) & (m.ratios == m.ratios_driver)).sum())
    replays.append(dict(run=run, replay=label, n_trials=n_trials, sampled_events=len(sampled),
                        **stats(x, own), above_0_01=int((rot > .01).sum()),
                        same_grades_and_counts=same, largest_probability_difference=float(dp),
                        largest_misfit_difference=float(dm), largest_rotation_not_sampled=float(
                            rot[~rot.index.isin(sampled)].max()),
                        within_print=bool(rot.max() <= WITHIN_PRINT["rotation"] and dp <= WITHIN_PRINT["probability"]
                                          and dm <= WITHIN_PRINT["misfit"] and same == len(m)),
                        **stream_pattern(rot, sampled), **extra))


reading_tables, replays, replay_events, replay_sets, pr47_checks = [], [], [], {}, []
for run in ("2", "3"):
    n, c1 = file_control(run, n_trials=1)
    rows, planes_driver, log = run_driver(n, c1, bindir=RAYS3 if run == "3" else V12["O3"])
    if run == "3":
        # the diagnostic copy prints what the unmodified driver prints, every solution in full, with one
        # trial and thirty; the mechanisms compared with are the unmodified driver's
        rows_unmodified, _, log_unmodified = run_driver(n, c1)
        assert pd.DataFrame(exact_angles(rows, log)).equals(pd.DataFrame(exact_angles(rows_unmodified, log_unmodified)))
        r30, _, l30 = run_driver(*file_control(run), bindir=RAYS3)
        u30, _, lu30 = run_driver(*file_control(run))
        assert pd.DataFrame(exact_angles(r30, l30)).equals(pd.DataFrame(exact_angles(u30, lu30)))
        own = preferred(exact_angles(rows_unmodified, log_unmodified))
    else:
        own = preferred(exact_angles(rows, log))
    reading = driver_reading(log)
    _, _, traced, inputs = hash_seis(run, exe["O3"], n_trials=1, profile=True)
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
            r["takeoff_hash"] = 90.0  # observations hash_seis leaves out (beyond max_distance, emergent)
        for k, v in cols.items():
            r.loc[j.position.to_numpy(), k] = np.asarray(v, float)
        return r

    # seis first, for the events it samples (more than 500 acceptable mechanisms)
    reading_cols = dict(azimuth=j.azimuth, takeoff_hash=j.takeoff_hash, log_sp=j.log_sp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrays = hash.focal_mechanism_inputs(cat, stations, catalog_kwargs(run)[0], sp_ratios=catalog_kwargs(run)[1].get(
            "sp_ratios"), max_distance=catalog_kwargs(run)[1]["max_distance"])
    v = values(**reading_cols)
    given_arrays = dict(arrays, azimuth=v.azimuth.to_numpy(), takeoff=180 - v.takeoff_hash.to_numpy(),
                        log_sp_ratio=v.log_sp.to_numpy(), azimuth_sigma=np.zeros(len(v)),
                        takeoff_sigma=np.zeros(len(v)))
    for k in ("tables", "depth", "depth_sigma"):
        given_arrays.pop(k)
    r = hash.focal_mechanisms_arrays(**given_arrays, **dict(options, n_trials=1, seed=0), max_output=500,
                                     max_distance=catalog_kwargs(run)[1]["max_distance"],
                                     min_observations=catalog_kwargs(run)[1].get("min_observations", 8))
    seis_given = arrays_rows(r, arrays["event_id"])
    full, planes_full, _, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**reading_cols), exact=True)
    against("hash_seis given the driver's reading, in full", run, full, own)
    rounded, planes_rounded, _, _ = hash_seis(run, exe["O3"], n_trials=1, rays=values(**reading_cols))
    against("hash_seis given the driver's reading, with write_input's decimals", run, rounded, own)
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
        x = hash_seis(run, exe["O3"], n_trials=1, profile=True, rays=values(log_sp=j.log_sp), exact=True)[0]
        against("hash_seis given the driver's S/P ratios, its own rays (the vz file)", run, x, own)
    # the drivers' geometry, from the files: flat earth from the station row the driver used, traced by
    # hash_seis in the vz file (with the driver's S/P ratios); then from the rows seis used
    flat_rows = dict(azimuth=j.flat_azimuth, distance=j.flat_distance, log_sp=j.log_sp)
    x, _, traced_flat, _ = hash_seis(run, exe["O3"], n_trials=1, profile=True, rays=values(**flat_rows), exact=True)
    t = traced_flat.assign(position=inputs.offsets[traced_flat.event_index.to_numpy()] + traced_flat.observation)
    t = t.set_index("position").loc[j.position]
    reading_tables[-1]["takeoff_flat"] = t.takeoff_hash.to_numpy()
    against("hash_seis on the drivers' geometry: flat earth, the driver's station rows, the vz file", run, x, own,
            rounded=rounded, largest_takeoff_difference=float(np.abs(t.takeoff_hash.to_numpy() - j.takeoff_hash.to_numpy()).max()))
    x = hash_seis(run, exe["O3"], n_trials=1, profile=True, exact=True,
                  rays=values(azimuth=j.flat_azimuth_seis_row, distance=j.flat_distance_seis_row, log_sp=j.log_sp))[0]
    against("hash_seis on flat earth from seis's station rows, the vz file", run, x, own, rounded=rounded)
    # the drivers' geometry in single precision, computed as they compute it (flat_earth32)
    rows32 = dict(azimuth=j.flat32_azimuth, distance=j.flat32_distance, log_sp=j.log_sp)
    as_printed = int(j.flat32_azimuth_as_printed.sum())
    x, _, traced32, _ = hash_seis(run, exe["O3"], n_trials=1, profile=True, rays=values(**rows32), exact=True)
    t = traced32.assign(position=inputs.offsets[traced32.event_index.to_numpy()] + traced32.observation)
    t = t.set_index("position").loc[j.position]
    against("hash_seis on the drivers' geometry in single precision, the vz file", run, x, own,
            azimuths_as_printed=f"{as_printed} of {len(j)}",
            largest_takeoff_difference=float(np.abs(t.takeoff_hash.to_numpy() - j.takeoff_hash.to_numpy()).max()))
    # thirty trials, as the story ran (and with all five models): the same geometry against the driver's
    # own thirty-trial solutions; both draw HASH's random numbers in the same order
    for run_m in (run, run + "_all"):
        own30 = driver_full(*file_control(run_m))
        x = hash_seis(run_m, exe["O3"], profile=True)[0]
        against("hash_seis on the study's geometry, the vz files", run_m, x, own30, n_trials=30)
        x = hash_seis(run_m, exe["O3"], profile=True, exact=True, rays=values(**flat_rows),
                      keep_output=(stock := {}))[0]
        against("hash_seis on the drivers' geometry: flat earth, the driver's station rows, the vz files", run_m, x,
                own30, n_trials=30)
        hash_seis(run_m, PR47 / "hash_seis", profile=True, exact=True, rays=values(**flat_rows),
                  keep_output=(flagged := {}))
        pr47_checks.append(dict(program="hash_seis", run=run_m, n_trials=30, input="the drivers' geometry",
                                same_print=stock == flagged))
        x = hash_seis(run_m, exe["O3"], profile=True, exact=True, rays=values(
            azimuth=j.flat_azimuth_seis_row, distance=j.flat_distance_seis_row, log_sp=j.log_sp))[0]
        against("hash_seis on flat earth from seis's station rows, the vz files", run_m, x, own30, n_trials=30)
        x = hash_seis(run_m, exe["O3"], profile=True, exact=True, rays=values(**rows32), keep_output=(stock := {}))[0]
        against("hash_seis on the drivers' geometry in single precision, the vz files", run_m, x, own30, n_trials=30,
                azimuths_as_printed=f"{as_printed} of {len(j)}")
        hash_seis(run_m, PR47 / "hash_seis", profile=True, exact=True, rays=values(**rows32),
                  keep_output=(flagged := {}))
        pr47_checks.append(dict(program="hash_seis", run=run_m, n_trials=30,
                                input="the drivers' geometry in single precision", same_print=stock == flagged))
        if run_m.endswith("_all"):
            # the shared stream, directly: single precision but for the sensitive event, in double precision
            mixed = {k: rows32[k].where(j.event_id.to_numpy() != SENSITIVE, flat_rows[k]) for k in rows32}
            x = hash_seis(run_m, exe["O3"], profile=True, exact=True, rays=values(**mixed))[0]
            against(f"hash_seis on the drivers' geometry in single precision, {SENSITIVE} in double precision, "
                    "the vz files", run_m, x, own30, n_trials=30)
    # the shared stream: the same replay with the sensitive event left out of both inputs
    for run_m in (run, run + "_all"):
        own30 = driver_full(*file_control(run_m), drop=SENSITIVE)
        x = hash_seis(run_m, exe["O3"], profile=True, exact=True, rays=values(**flat_rows), drop=SENSITIVE)[0]
        against(f"hash_seis on the drivers' geometry, the vz files, without {SENSITIVE}", run_m, x, own30,
                n_trials=30)
reading_tables = pd.concat(reading_tables, ignore_index=True)
pd.concat(replay_events, ignore_index=True).to_csv(OUT / "oracle_driver_replay_events.csv", index=False)
reading_tables.to_csv(OUT / "oracle_driver_rays.csv", index=False)
pd.DataFrame(replays).to_csv(OUT / "oracle_driver_replays.csv", index=False)

# seis PR #47's per-file flags (fmamp_subs.f -fno-automatic, uncert_subs.f -finit-integer=1), which the
# builds of bbe14a0 lack: the sample drivers built with them print the same on every run's files
for run_m in FILE_RUNS:
    for trials in (1, None):
        number, lines = file_control(run_m, n_trials=trials)
        plain, with_flags = run_driver(number, lines), run_driver(number, lines, bindir=PR47)
        planes_same = (plain[1] is None and with_flags[1] is None) or (
            plain[1].keys() == with_flags[1].keys() and all(plain[1][k].equals(with_flags[1][k]) for k in plain[1]))
        pr47_checks.append(dict(
            program=f"hash_driver{number}", run=run_m, n_trials=int(lines[{1: 8, 2: 9, 3: 8}[number]]),
            input="the files", same_print=bool(plain[2] == with_flags[2] and planes_same
                                               and pd.DataFrame(plain[0]).equals(pd.DataFrame(with_flags[0])))))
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


# --- 7. One trial, inside the search: the rays and acceptable mechanisms of both programs -----
# hash_seis prints its acceptable planes and first-trial rays; hash_driver1 its first 300 acceptable
# planes. Sets are compared as double-couple moment tensors, matched one to one.
sets_in = {}
r1 = hash.focal_mechanisms_arrays(
    p.azimuth.to_numpy() % 360, p.epicentral_distance.to_numpy(),
    p.polarity.map({"positive": 1, "negative": -1}).to_numpy(int), p.onset.eq("impulsive").to_numpy(),
    np.r_[0, counts.cumsum()], takeoff=p.takeoff.to_numpy(),
    azimuth_sigma=p.azimuth_uncertainty.fillna(0).to_numpy(), takeoff_sigma=p.takeoff_uncertainty.fillna(0).to_numpy(),
    event_id=events1.event_id.to_numpy(), max_output=500, max_distance=120000, **dict(options, n_trials=1, seed=0))
rows, planes1, log1 = run_driver(1, control(1, n_trials=1))
assert np.array_equal(preferred(exact_angles(rows, log1))[angles].to_numpy(),
                      single_oracle["1"][angles].to_numpy())  # section 5's run
acc1 = pd.DataFrame({k: r1[f"acceptable_{k}"] for k in ("event", "strike", "dip", "rake")})
sets_in["1"] = [(e, acc1[acc1.event == k], r1["n_acceptable"][k], planes1[str(e)], np.nan, "hash_driver1")
                for k, e in enumerate(events1.event_id)]
rays_in = {}
for run in ("2", "3"):
    _, mine_r, arrays = seis_tables(run)
    o, planes, obs, inputs = hash_seis(run, n_trials=1)
    ids = inputs.events.event_id.to_numpy()
    assert list(ids) == list(arrays["event_id"])
    n_oracle = dict(zip(o.event_id, o.n_acceptable))
    acc = pd.DataFrame({k: mine_r[f"acceptable_{k}"] for k in ("event", "strike", "dip", "rake")})
    sets_in[run] = [(e, acc[acc.event == k], mine_r["n_acceptable"][k], planes[planes.event_index == k],
                     n_oracle[e], "hash_seis") for k, e in enumerate(ids)]
    # the rays, joined by the event's observation number (hash_seis numbers each event's observations)
    used = pd.DataFrame(dict(event=mine_r["used_event"], azimuth=mine_r["used_azimuth"] % 360,
                             takeoff=180 - mine_r["used_takeoff"],  # HASH measures from the upward vertical
                             observation=mine_r["used_observation"] - arrays["offsets"][mine_r["used_event"]]))
    j = used.merge(obs, left_on=["event", "observation"], right_on=["event_index", "observation"], how="outer",
                   indicator=True)
    assert (j._merge == "both").all() and np.allclose(j.azimuth_x, j.azimuth_y, rtol=0, atol=6e-4), run
    rays_in[run] = j.assign(takeoff_difference=(j.takeoff - j.takeoff_hash).abs()).groupby("event").takeoff_difference.max()

everything = pd.concat([x[1] for v in sets_in.values() for x in v])
# seis's angles are unrounded and the original's rounded (one bound), or both are printed (two
# bounds, hash_driver2 against hash_seis): three bounds leave a margin
tol = 3 * rounding_bound(everything)
inside, closest = [], np.inf
for run, items in sets_in.items():
    single_run = single[single.run == run].set_index("event_id")
    for k, (event_id, sa_planes, n_acc, sb_planes, n_orig, program) in enumerate(items):
        sa, sb = tensors(sa_planes), tensors(sb_planes)
        closest = min(closest, nearest_distinct(sa))
        common = matched(sa, sb, tol)
        printed_limit = 300 if run == "1" else 500
        inside.append(dict(
            run=run, event_id=event_id, original=program, n_acceptable=n_acc, n_acceptable_oracle=n_orig,
            sampled=n_acc > 500, acceptable=len(sa), acceptable_oracle=len(sb), common=common,
            identical_set=common == len(sa) == len(sb),
            # hash_driver1 prints only the first 300 of its set: then all of them are in seis's
            printed_part_in_set=bool(len(sb) == printed_limit < len(sa) and common == len(sb)),
            largest_takeoff_difference=rays_in[run].loc[k] if run in rays_in else np.nan,
            rotation=single_run.loc[event_id, "rotation"],
            probability_difference=abs(single_run.loc[event_id, "probability"]
                                       - single_run.loc[event_id, "probability_oracle"])))
inside = pd.DataFrame(inside)
inside.to_csv(OUT / "oracle_single_trial_sets.csv", index=False)

# hash_driver2's own sets against hash_seis's given its reading, in full and with write_input's decimals
# (both printed: two bounds)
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
    entry = {
        "median rotation, degrees": dict(tolerance="below 0.02", observed=float(np.median(rot)),
                                         met=bool(np.median(rot) < .02)),
        "events above 0.1 degree": dict(tolerance=5, observed=int((rot > .1).sum()), met=bool((rot > .1).sum() <= 5)),
        "events above 0.1 degree, not sampled": dict(tolerance=5, observed=int((rot[unsampled] > .1).sum()),
                                                     met=bool((rot[unsampled] > .1).sum() <= 5)),
        "events above 5 degrees": dict(tolerance=0, observed=int((rot > 5).sum()), met=bool((rot > 5).sum() == 0)),
        # the test's limit: 0.01, or 0.04 where seis has more than 500 acceptable mechanisms (sampled)
        "largest probability difference, sampled": dict(
            tolerance=.04, observed=float(gp[~unsampled].max()) if (~unsampled).any() else None,
            met=bool(gp[~unsampled].max() <= .04) if (~unsampled).any() else True),
        "largest probability difference, not sampled": dict(
            tolerance=.01, observed=float(gp[unsampled].max()), met=bool(gp[unsampled].max() <= .01)),
        "same grades, polarity and S/P counts": dict(tolerance="all", observed=int(counts_same.sum()),
                                                     met=bool(counts_same.all()))}
    if run == "1":
        # hash_driver1's angles are those of its standard output, in full; its probabilities have two decimals
        entry["largest probability difference, not sampled"].update(
            tolerance=.005, reason="the rounding of the printed probability (0.01)",
            met=bool(gp[unsampled].max() <= .005 + 1e-12))
    one_trial[run] = entry
save("oracle_tolerances", {
    "source": "seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis bbe14a0): the one-trial "
              "limits of tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    "one_trial": one_trial,
    "monte_carlo": {"note": "like for like: hash_seis for examples 2 and 3; example 1's like-for-like oracle is "
                            "hash_driver1, the original as distributed, recorded under 'sample drivers, v1.2, -O3'. "
                            "The -O0 builds are not compared with seis: at -O0 HASH v1.2's FOCALAMP_MC ignores the "
                            "S/P ratios after the first event (seis PR #47)", **mc_limits},
    "acceptable_sets": dict(print_step_degrees=PRINT_STEP, rounding_bound=tol / 3, tolerance=tol,
                            nearest_distinct_mechanisms=closest),
    "pr47_flags": {
        "note": "the v1.2 sample drivers and hash_seis at -O3 with seis PR #47's per-file flags (fmamp_subs.f "
                "-fno-automatic, uncert_subs.f -finit-integer=1; build/hash/v1.2/O3-flags) against the builds without "
                "them, which the study's comparisons use. The drivers: the same standard output, solutions and "
                "acceptable planes, on every run's files with one trial and with 30. hash_seis: the same output file "
                "and standard output, byte for byte, on the drivers' geometry in double and in single precision with "
                "30 trials",
        "checks": pr47_checks, "all_same": all(c["same_print"] for c in pr47_checks)},
    "drivers_reading": {
        "note": "hash_seis (v1.2's build, -O3) given each sample driver's own first-trial reading in full, against "
                "the driver with one trial: the same within the prints (hash_seis prints angles with two decimals, "
                "the drivers probabilities and misfits with two); results/oracle_driver_replays.csv",
        **{run: {k: dict(tolerance=WITHIN_PRINT[t], observed=float(r[o]), met=bool(r[o] <= WITHIN_PRINT[t]))
                 for k, t, o in (("largest rotation, degrees", "rotation", "largest_rotation"),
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
              "like for like": "hash_driver1 (v1.2, -O3) for example 1; hash_seis with seis's tables (SEIS_BIN_DIR, "
                               "-O3) for the modelled rays; build/hash/seis/O0 only against -O3 (section 8)"},
    rot5_identical_printed=rot5))
