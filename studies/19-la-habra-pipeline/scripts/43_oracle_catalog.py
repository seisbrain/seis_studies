# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the catalog stages, each on seis's own output from the stage before
(scripts/02_catalog.py), through the reference wrappers seis's oracle tests use:

1. Association: PyOcto 0.2.2 on the stations, picks, travel-time table and settings that seis's
   `octo.associate` passes to its core (scripts/chain_oracle.py, `Octo`): the front end (projection,
   seis's eikonal table of the model, defaults) is seis's, the search PyOcto's. seis again with
   `legacy_pyocto=True`, which undoes its deviations 1 and 2 (seis-octo PORTING.md).
2. Location: Hypoinverse 1.41 (hyp2000) through seis.test.reference.hypoinverse on seis's Octo events,
   compared as seis's oracle test compares (chain_oracle.compare_locations) on the pick times both
   then have (the wrapper's phase cards, 0.01 s; the verdict) and on seis's own. The model has 61
   layers and the original holds 20, so it is hyp2000 rebuilt with NLYR=64
   (scripts/41_build_hyp2000.sh), checked against the unchanged build on the model's top 20 layers.
   Then seis on the files hyp2000 read (the trials to 0.01 minute, 0.01 km and 0.01 s, the model to
   the CRH format's 0.01 km/s), which at that rounding gives adjacent layers equal velocities; both
   once more on CRH files without such ties (the ties merged, as seis's read_crh merges them, and
   the velocities to 0.001 km/s); and on each set of files the original against itself, from trials
   moved by one unit of their print and restarted from its own solutions (as studies/14 does).
3. Relocation: GrowClust (the original Fortran 90) through seis.test.reference.growclust on seis's
   located catalog and seis's differential times, written in full (the wrapper prints the
   differential times and coefficients to 5 and 4 decimals, the origin times to 0.1 ms and the
   positions to 1e-6 degrees and 0.1 m; as it prints them, an experiment). Then the two causes of
   differences seis's GrowClust PORTING.md gives, removed one at a time and together: the original
   in double precision (scripts/42_build_growclust_f64.sh) and seis given the original's rounded
   interpolated model.
4. Mechanisms: HASH v1.2 (hash_seis, seis's reference build) through seis.test.reference.hash on
   seis's polarities. Every event has more than the 500 acceptable mechanisms HASH keeps, so even
   one trial draws a random sample, and the study's 30 trials random perturbations, each program
   with its own random numbers: 40 realizations of each (seis's seeds 0 to 39; the original's one
   random stream moved on by shifting the order of the events), compared as seis-hash's own
   Monte-Carlo test compares them, against each program's spread.

Writes results/oracle_catalog.json and the per-item tables oracle_octo_events.csv,
oracle_locations.csv, oracle_location_files.csv, oracle_arrivals.csv, oracle_growclust.csv,
oracle_hash.csv, and the originals' results in the study's formats for
scripts/45_oracle_acceptance.py: oracle_hypo.csv, oracle_grow.csv, oracle_mechanisms.csv.
"""

from pathlib import Path
import hashlib
import inspect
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


def on_files(wd, legacy=False, **stop):
    """seis on the station, phase and CRH files hyp2000 read in `wd` (the header trials, the same
    ZTR, MIN and ERR): its origins, by event row. `stop`: other thresholds of the stop test."""
    data, _ = hypo.io.read_inputs(Path(wd) / "seis.sta", Path(wd) / "seis.phs", trials="header")
    _, p_model = hypo.io.read_crh(Path(wd) / "seis_p.crh")
    _, s_model = hypo.io.read_crh(Path(wd) / "seis_s.crh")
    out = hypo.locate_arrays(**data, p_model=p_model, s_model=s_model, legacy_hypoinverse141=legacy,
                             **commands(wd), **stop)
    return pd.DataFrame(dict(seconds=out["origin_time"], latitude=out["latitude"], longitude=out["longitude"],
                             depth=out["depth"], rms=out["rms"], iterations=out["iterations"].astype(float),
                             located=out["status"] == 0))


def at_stops(wd, stops, legacy=False):
    """`on_files`, each event ended at hyp2000's own iteration (`stops`, by event row) instead of its own.
    Only the two thresholds of the stop test change, the RMS change (`min_rms_change`) or the step
    (`min_adjustment`) below which it stops; the iterations before the stop do not depend on them. Each
    event takes its origin from the first threshold that ends it there; one that none does is left out."""
    found = {}
    for change, step in [*((c, 1e-6) for c in np.geomspace(1e-8, 1.0, 161)),
                         *((1e-12, s) for s in np.geomspace(1e-2, 1e5, 141))]:
        x = on_files(wd, legacy, min_rms_change=float(change), min_adjustment=float(step))
        found.update({k: x.loc[k] for k in stops.index if k not in found and x.iterations[k] == stops[k]})
        if len(found) == len(stops):
            break
    return pd.DataFrame(found).T.sort_index().astype(dict.fromkeys(x.columns, float) | dict(located=bool))


def archive_origins(wd):
    """hyp2000's own origins from its archive, by event row: seconds since 1970, depth in m below sea
    level, as printed (0.01 s, 0.01 minute, 0.01 km)."""
    rows = []
    stop = print_file(wd)[0]
    for x in hypo_formats.read_archive(Path(wd) / "seis.arc"):
        rows.append(dict(row=x.event_id - 1, seconds=x.time.timestamp, latitude=x.latitude, longitude=x.longitude,
                         depth=x.depth * 1000, rms=x.rms, iterations=float(stop.get(x.event_id - 1, np.nan))))
    return pd.DataFrame(rows).set_index("row")


def compare_origins(a, b):
    """Origins `a` (seis) against `b` (hyp2000) by event row, with the tolerances of seis's oracle test
    for the quantities an origin has (chain_oracle.HYPO_TOLERANCE): per event and in summary."""
    m = a.join(b, rsuffix="_oracle", how="inner")
    m = m[m.located]
    rows = pd.DataFrame(dict(
        horizontal=[gps2dist_azimuth(p, q, r, s)[0] for p, q, r, s in
                    zip(m.latitude, m.longitude, m.latitude_oracle, m.longitude_oracle)],
        depth=(m.depth - m.depth_oracle).abs(), time=(m.seconds - m.seconds_oracle).abs(),
        rms=(m.rms - m.rms_oracle).abs()), index=m.index)
    tol = {k: co.HYPO_TOLERANCE[k] for k in rows.columns}
    within = np.logical_and.reduce([rows[k] <= t for k, t in tol.items()])
    rows = rows.assign(seis_depth=m.depth, oracle_depth=m.depth_oracle, seis_rms=m.rms, oracle_rms=m.rms_oracle,
                       iterations=m.iterations, iterations_oracle=m.iterations_oracle, within=within)
    same_stop = rows.iterations == rows.iterations_oracle
    return rows, dict(events=len(b), compared=len(rows), within_all=int(within.sum()), tolerance=tol,
                      largest={k: float(rows[k].max()) for k in tol}, median={k: float(rows[k].median()) for k in tol},
                      same_stop_iteration=int(same_stop.sum()),
                      outside_with_another_stop=int((~rows.within & ~same_stop).sum()))


catalog = core.to_catalog(events)
assert origins_csv(hypo.locate(catalog, inv, model, trial_depth=TRIAL)) == (OUT / "hypo.csv").read_text()
cards = co.on_cards(catalog)
moved = [abs(a.time - b.time) for e, f in zip(catalog, cards) for a, b in zip(e.picks, f.picks)]
location, per_event, arrivals = {}, [], []
with tempfile.TemporaryDirectory() as wd:
    oracle_located = hyp2000(catalog, workdir=wd)
    crh_ties = {wave: ties(Path(wd) / f"seis_{wave}.crh") for wave in "ps"}
    trial_commands = commands(wd)
runs = {"seis's times": hypo.locate(catalog, inv, model, trial_depth=TRIAL),
        "card times": hypo.locate(cards, inv, model, trial_depth=TRIAL),
        "card times, legacy": hypo.locate(cards, inv, model, trial_depth=TRIAL, legacy_hypoinverse141=True)}
for name, result in runs.items():
    rows, summary = co.compare_locations(result, oracle_located)
    # per event: the origin within the oracle test's tolerances (epicentre, depth, time, RMS)
    event_keys = ["horizontal", "depth", "time", "rms"]
    summary["events_within"] = int(np.logical_and.reduce(
        [(rows[k] <= co.HYPO_TOLERANCE[k]).to_numpy() for k in event_keys]).sum())
    summary["events"] = len(rows)
    summary["median"] = {k: float(rows[k].median()) for k in event_keys}
    if name.startswith("card times"):
        summary["verdict"] = co.location_verdict(summary, legacy=name.endswith("legacy"))
    else:
        summary["input"] = co.SEIS_TIMES
    location[name] = summary
    per_event.append(rows.assign(run=name))
    arrivals.append(co.arrivals_table(result, oracle_located).assign(run=name))
# The equal velocities. The study's model has none, but seis's reference wrapper writes the CRH files
# to 0.01 km/s at this seis commit (F5.2 reads an explicit decimal point, so three decimals fit, and
# since seis#57, 31a10004, it writes them), which makes adjacent layers equal (ties()). A source in the
# upper of two such layers never gets hyp2000's direct ray; seis's read_crh merges them (seis-hypoinverse
# PORTING.md at 31a10004, "Adjacent layers of equal velocity are merged"). Which events' iterations in hyp2000 reach such a layer; then both programs
# on CRH files without ties: the ties merged (the model seis's read_crh makes of the wrapper's
# files), and the velocities to 0.001 km/s. On each set of files: seis (legacy and default) against
# the original, and the original against itself, from trials moved by one unit of their print
# (0.01 minute, which the wrapper writes exactly) and restarted from its own solutions.
def started_at(solution=None, north=0, east=0):
    """The Octo events with their trial origins replaced by a solution (by event row), or moved by
    whole units of 0.01 minute."""
    o = events.origins.copy()
    if solution is not None:
        sol = solution.reindex(range(len(o)))
        o["time"] = pd.to_datetime(sol.seconds.to_numpy(), unit="s").astype(o["time"].dtype)
        o["latitude"], o["longitude"], o["depth"] = sol.latitude.to_numpy(), sol.longitude.to_numpy(), sol.depth.to_numpy()
    assert o.event_id.tolist() == events.events.event_id.tolist()  # one origin per event, in row order
    o["latitude"] += north / 6000
    o["longitude"] += east / 6000
    return core.to_catalog(EventTables(**{**events.as_dict(), "origins": o}))


VARIANTS = {f"trial {name}": dict(north=n, east=e) for name, n, e in
            (("0.01' north", 1, 0), ("0.01' south", -1, 0), ("0.01' east", 0, 1), ("0.01' west", 0, -1))}
SPREAD = ["horizontal", "depth", "time"]
bands = crh_ties["p"] + crh_ties["s"]
location["ties"] = dict(
    note="CRH layers (top, next top, km below the model top) whose velocity at 0.01 km/s equals the next layer's, "
         "in the files of seis's reference wrapper; in_full: pairs equal in the study's model itself",
    p=crh_ties["p"], s=crh_ties["s"],
    in_full={wave: int((np.diff(model["v" + wave].values) == 0).sum()) for wave in "ps"})
assert not any(location["ties"]["in_full"].values())
tie_rows = []
for files_name, writer in (("the wrapper's, 0.01 km/s", None), ("ties merged", crh_ties_merged),
                           ("velocities to 0.001 km/s", crh_three_decimals)):
    with tempfile.TemporaryDirectory() as wd:
        hyp2000(catalog, workdir=wd, crh=writer)
        left = {wave: ties(Path(wd) / f"seis_{wave}.crh") for wave in "ps"}
        assert bool(left["p"] or left["s"]) == (writer is None)
        theirs = archive_origins(wd)
        mine = {"legacy": on_files(wd, legacy=True), "default": on_files(wd)}
        there = {"legacy": at_stops(wd, theirs.iterations, legacy=True), "default": at_stops(wd, theirs.iterations)}
        depths = print_file(wd)[1]
    visited = pd.Series({k: visits(depths.get(k, []), bands) for k in theirs.index})
    spread, itself = [], {}
    for vname, kw in [*VARIANTS.items(), ("restart from its own solution", dict(solution=theirs))]:
        with tempfile.TemporaryDirectory() as wd:
            hyp2000(started_at(**kw), workdir=wd, crh=writer)
            rows_v, itself[vname] = compare_origins(archive_origins(wd).assign(located=True), theirs)
        spread.append(rows_v[SPREAD])
    spread = pd.concat(spread).groupby(level=0).max()
    summary = {"the original against itself": itself,
               "largest change of the original": {k: float(spread[k].max()) for k in SPREAD}}
    for mode, x in mine.items():
        rows, summary[mode] = compare_origins(x, theirs)
        own = np.logical_and.reduce([(rows[k] <= spread[k].reindex(rows.index) + 1e-9).to_numpy() for k in SPREAD])
        outside = ~rows.within.to_numpy()
        summary[mode].update(outside=int(outside.sum()), outside_within_the_originals_spread=int((own & outside).sum()),
                             beyond_the_spread_largest={k: float(rows[k][outside & ~own].max()) if (outside & ~own).any()
                                                        else 0.0 for k in SPREAD},
                             outside_visiting_a_tie=int((visited.reindex(rows.index).to_numpy() & outside).sum()),
                             within_visiting_a_tie=int((visited.reindex(rows.index).to_numpy() & ~outside).sum()))
        # Ended at the original's own iteration: is what is left of the difference only where each stops?
        rows_there, s = compare_origins(there[mode], theirs)
        within_there = rows_there.within.reindex(rows.index, fill_value=False).to_numpy()
        remain = outside & ~within_there
        summary[mode]["ended_at_the_originals_iteration"] = dict(
            reached=len(rows_there), within_all=s["within_all"], largest=s["largest"],
            outside_by_itself_now_within=int((outside & within_there).sum()), outside_both=int(remain.sum()),
            outside_both_not_reached=int((remain & ~rows.index.isin(rows_there.index)).sum()),
            outside_both_within_the_originals_spread=int((remain & own).sum()),
            outside_both_largest={k: float(np.nan_to_num(rows_there[k].reindex(rows.index)[remain].max())) for k in SPREAD},
            outside_both_largest_by_itself={k: float(np.nan_to_num(rows[k][remain].max())) for k in SPREAD})
        rows = rows.join(rows_there[[*SPREAD, "rms", "within"]].add_suffix("_at_oracle_stop"))
        tie_rows.append(rows.join(spread.add_prefix("oracle_spread_")).assign(
            files=files_name, mode=mode, within_the_originals_spread=own, visited_a_tie=visited.reindex(rows.index))
            .reset_index(names="row"))
    summary["equal adjacent velocities"] = left
    summary["original's iterations reaching a tie"] = int(visited.sum())
    location.setdefault("files", {})[files_name] = summary
    if writer is None:
        stock_origins = theirs
    elif writer is crh_three_decimals:
        fine_origins = theirs
pd.concat(tie_rows).to_csv(OUT / "oracle_location_files.csv", index=False)
# What separates seis as run from the original, one thing at a time, and how many of the events are
# within the tolerances after each; the verdict is that of the last step. What is documented: the
# reference inputs' decimals and the stop test, the merged layers, and what legacy mode reverts.
fine = location["files"]["velocities to 0.001 km/s"]
end = fine["legacy"]["ended_at_the_originals_iteration"]
location["steps"] = [dict(step=step, events_within=int(n)) for step, n in (
    ("as run, the card times", location["card times"]["events_within"]),
    ("and the wrapper's trial and model files, equal layers merged by seis",
     location["files"]["the wrapper's, 0.01 km/s"]["default"]["within_all"]),
    ("and no equal layers for either program (velocities to 0.001 km/s)", fine["default"]["within_all"]),
    ("and legacy_hypoinverse141=True", fine["legacy"]["within_all"]),
    ("and, if outside, ended at the original's own iteration", fine["legacy"]["compared"] - end["outside_both"]))]
location["verdict"] = (
    "agrees within tolerance" if not location["card times"]["verdict"].startswith("differs") else
    "differs: documented deviation (seis-hypoinverse PORTING.md at 31a10004: the reference inputs and the stop test, "
    "the merged layers of equal velocity, and the deviations legacy mode reverts)" if end["outside_both"] == 0 else
    f"differs: not explained ({end['outside_both']} of {fine['legacy']['compared']} events, after every documented cause)")
# The original itself, on the wrapper's files against those to 0.001 km/s: what the ties change in it.
location["hyp2000, 0.01 against 0.001 km/s"] = compare_origins(stock_origins.assign(located=True), fine_origins)[1]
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
grow_rows, relocation = [], {}
for name, (mine, theirs) in pairs.items():
    m = mine.join(theirs, rsuffix="_oracle", how="inner")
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
                            percentiles={f"p{q}": dict(horizontal_m=float(np.percentile(h, q)),
                                                       vertical_m=float(np.percentile(v, q))) for q in (50, 90, 99)},
                            within_one_printed_digit=int(np.sum(
                                ((m.latitude - m.latitude_oracle).abs() <= 1.0001e-5).to_numpy()
                                & ((m.longitude - m.longitude_oracle).abs() <= 1.0001e-5).to_numpy() & (v <= 1.0001))))
    grow_rows.append(m.assign(run=name, horizontal=h, vertical=v).reset_index())
# seis-growclust PORTING.md, "Tolerances": against the single-precision original, over all events,
# p50 at most 1.5 m, p90 at most 30 m and 60 m, p99 at most 75 m and 600 m (horizontal, vertical),
# at most 0.5 % of the events relocated differently; against the double-precision original with the
# original's rounded model, one unit in the last printed digit (1e-5 degrees, 1 m).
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
y["limits"] = {"events within one printed digit": dict(tolerance=y["events"], observed=y["within_one_printed_digit"],
                                                       met=y["within_one_printed_digit"] == y["events"])}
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
    "and its rounded interpolated model: with both removed every event is within one printed digit)"
    if all(v["met"] for v in y["limits"].values()) else "differs: not explained")


# --- 4. Mechanisms: HASH v1.2 on seis's polarities ----------------------------------------------
# Every event has more acceptable mechanisms than the 500 HASH keeps, so even one trial draws a
# random sample of them, and 30 trials draw random perturbations: each program uses its own random
# numbers (seis-hash PORTING.md, deviations 8 and 9). So each program runs many times, and seis is
# compared with the original as each is with itself: seis with seeds 0, 1, ...; the original with
# the events in another order, since it draws from one stream for the whole run: a cyclic shift that
# starts at the k-th event with a mechanism. (An event with too few polarities draws nothing, so
# starting one such event later repeats the run before.) Seed 0 is the study's run.
REALIZATIONS = 40
ONE_TRIAL = 20
MAIN_SCSN = (130.0, 55.0, 165.0)
COLUMNS = ["strike_1", "dip_1", "rake_1", "quality", "probability", "n_acceptable", "station_polarity_count",
           "misfit"]


def preferred(result):
    """Each event's preferred mechanism."""
    return result.focal_mechanisms.query("preferred").set_index("event_id")[COLUMNS]


def reordered(cat, k):
    """The polarity catalog with its events cyclically shifted to start at the k-th event with a
    mechanism (every other table as it is): the original draws its random numbers from one stream,
    event after event, and at least 500 for each event with a mechanism."""
    tables = cat.as_dict()
    ev = tables["events"]
    shift = int(np.flatnonzero(ev.event_id.isin(one_seis[0].index))[k])
    tables["events"] = ev.iloc[np.roll(np.arange(len(ev)), -shift)].reset_index(drop=True)
    return EventTables(**tables)


def rotations(a, b):
    """The mechanisms of the events both solved, joined, with the rotation between them (degrees)."""
    m = a.join(b, rsuffix="_oracle", how="inner")
    sdr = ["strike_1", "dip_1", "rake_1"]
    return m.assign(rotation=[float(source.kagan_angle(*x, *y)) for x, y in
                              zip(m[sdr].to_numpy(), m[[c + "_oracle" for c in sdr]].to_numpy())])


def pair_statistics(a, b):
    """Two runs of all events: the median rotation, the mean absolute difference of probabilities,
    and the number of events whose grades differ (seis-hash PORTING.md, diff_mc.rs)."""
    m = rotations(a, b)
    return dict(median_rotation=float(m.rotation.median()),
                probability=float((m.probability - m.probability_oracle).abs().mean()),
                grades=int((m.quality != m.quality_oracle).sum()), events=len(m))


def noise(runs_a, runs_b=None):
    """pair_statistics over consecutive pairs: of one program with itself (runs k and k + 1), or of
    two programs (run k of each), averaged."""
    pairs = (zip(runs_a, runs_a[1:]) if runs_b is None else zip(runs_a, runs_b))
    stats_ = [pair_statistics(x, y) for x, y in pairs]
    return {k: float(np.mean([x[k] for x in stats_])) for k in stats_[0]} | dict(pairs=len(stats_))


settings = {k: v for k, v in YHS.items() if k != "n_trials"}
one_seis = [preferred(hash.focal_mechanisms(polar, inv, model, n_trials=1, seed=k, **settings))
            for k in range(ONE_TRIAL)]
one_legacy = [preferred(hash.focal_mechanisms(polar, inv, model, n_trials=1, seed=k, legacy_hash_v12=True,
                                              **settings)) for k in range(ONE_TRIAL)]
one_oracle = [preferred(ref_hash.focal_mechanisms(reordered(polar, k), inv, model, n_trials=1, **settings))
              for k in range(ONE_TRIAL)]
mc_seis = [preferred(hash.focal_mechanisms(polar, inv, model, seed=k, **YHS)) for k in range(REALIZATIONS)]
mc_legacy = [preferred(hash.focal_mechanisms(polar, inv, model, seed=k, legacy_hash_v12=True, **YHS))
             for k in range(REALIZATIONS)]
mc_oracle = [preferred(ref_hash.focal_mechanisms(reordered(polar, k), inv, model, **YHS))
             for k in range(REALIZATIONS)]
assert mc_seis[0].reset_index()[MECH].to_csv(index=False) == (OUT / "hash.csv").read_text()  # seed 0: the study's
hash_rows = []
for name, runs_ in (("one trial", one_seis), ("one trial, legacy_hash_v12", one_legacy),
                    ("30 trials", mc_seis), ("30 trials, legacy_hash_v12", mc_legacy)):
    oracle_runs = one_oracle if name.startswith("one") else mc_oracle
    for k, (x, y) in enumerate(zip(runs_, oracle_runs)):
        hash_rows.append(rotations(x, y).assign(run=name, realization=k).reset_index())
pd.concat(hash_rows, ignore_index=True).to_csv(OUT / "oracle_hash.csv", index=False)
# Every realization's preferred mechanisms, in the form of the study's hash.csv, for
# scripts/45_oracle_acceptance.py.
pd.concat([x.reset_index()[MECH].assign(program=name, realization=k) for name, runs_ in
           (("seis", mc_seis), ("seis, legacy_hash_v12", mc_legacy), ("original", mc_oracle))
           for k, x in enumerate(runs_)]).to_csv(OUT / "oracle_mechanisms.csv", index=False)

# seis-hash's own Monte-Carlo criteria (PORTING.md, diff_mc.rs): seis against the original, as
# the mean over pairs, at most 1.25 times the original against itself plus 1 degree (median
# rotation), plus 0.01 (mean absolute probability difference), and grade disagreements at most the
# original's own plus 2; and the mean over events of the probability difference (each program's
# mean over its realizations) within 3 standard errors of zero.
mechanisms = dict(acceptable=dict(
    note="acceptable mechanisms of each event with one trial (seis, seed 0); HASH keeps a random 500 of more",
    events=len(one_seis[0]), above_500=int((one_seis[0].n_acceptable > 500).sum()),
    min=int(one_seis[0].n_acceptable.min()), median=float(one_seis[0].n_acceptable.median()),
    max=int(one_seis[0].n_acceptable.max())))
for trials, runs_s, runs_l, runs_o in (("one trial", one_seis, one_legacy, one_oracle),
                                       ("30 trials", mc_seis, mc_legacy, mc_oracle)):
    itself = noise(runs_o)
    entry = {"the original against itself": itself, "seis against itself": noise(runs_s),
             "seis, legacy_hash_v12, against itself": noise(runs_l)}
    for name, runs_ in (("seis", runs_s), ("seis, legacy_hash_v12", runs_l)):
        x = noise(runs_, runs_o)
        p_mine = pd.concat([r.probability for r in runs_], axis=1).mean(axis=1)
        p_theirs = pd.concat([r.probability for r in runs_o], axis=1).mean(axis=1).reindex(p_mine.index)
        bias = (p_mine - p_theirs).dropna()
        x["probability_bias"] = dict(mean=float(bias.mean()), standard_error=float(bias.std(ddof=1) / np.sqrt(len(bias))))
        x["limits"] = {
            "median rotation, degrees": dict(tolerance=1.25 * itself["median_rotation"] + 1,
                                             observed=x["median_rotation"]),
            "probability difference": dict(tolerance=1.25 * itself["probability"] + 0.01, observed=x["probability"]),
            "grade disagreements": dict(tolerance=itself["grades"] + 2, observed=x["grades"]),
            "probability bias, standard errors": dict(tolerance=3.0, observed=abs(bias.mean()) / (
                bias.std(ddof=1) / np.sqrt(len(bias))))}
        for v in x["limits"].values():
            v["met"] = bool(v["observed"] <= v["tolerance"])
        entry[f"{name} against the original"] = x
    mechanisms[trials] = entry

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


for runs_ in (one_oracle, mc_oracle):  # every run of the original drew other numbers
    drawn = {x.sort_index().to_csv() for x in runs_}
    assert len(drawn) == len(runs_), f"{len(drawn)} distinct of {len(runs_)}"


def limits_met(trials, name):
    return all(v["met"] for v in mechanisms[trials][f"{name} against the original"]["limits"].values())


# The verdict is that of the study's 30 trials; one trial (only HASH's random 500 of the acceptable
# mechanisms) is an experiment.
mechanisms["limits_met"] = {f"{trials}, {name}": limits_met(trials, name) for trials in ("one trial", "30 trials")
                            for name in ("seis", "seis, legacy_hash_v12")}
mechanisms["verdict"] = (
    "agrees within random variation" if limits_met("30 trials", "seis") else
    "differs: documented deviation (seis-hash PORTING.md deviations 1 to 3: with legacy_hash_v12, which reverts "
    "them, every Monte-Carlo limit is met)" if limits_met("30 trials", "seis, legacy_hash_v12") else
    "differs: not explained")
mechanisms["seis_one_trial_limits"] = "seis's tests/oracle_tests/test_hash.py::test_single_trial_matches " \
    "(the same counts and grades, median rotation below 0.02 degrees) holds for events with at most 500 " \
    "acceptable mechanisms, where one trial is deterministic; here every event has more"

save("oracle_catalog", dict(association=association, location=location, relocation=relocation,
                            mechanisms=mechanisms,
                            settings=dict(octo=options, trial_depth=TRIAL, growclust=GROW, hash=YHS)))
print(json.dumps(dict(association=association, location={k: v for k, v in location.items()
                                                         if k not in ("crh_ties",)}), indent=1, default=str)[:8000])
