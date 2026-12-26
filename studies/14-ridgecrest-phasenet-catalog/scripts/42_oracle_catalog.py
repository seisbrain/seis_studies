# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the association and the location: PyOcto 0.2.2 and Hypoinverse 1.41.

Each stage's oracle gets the inputs seis's stage got (scripts/02_catalog.py):

1. Association: Octo is a port of PyOcto 0.2.2 (seis's crates/seis-octo/PORTING.md). The oracle is
   PyOcto itself (seis.test.reference.pyocto), on results/picks.csv as the study read it (times in
   seconds since the first pick, as Octo counts them; once more in seconds since 1970), the
   stations of the inventory (latitude, longitude, elevation less burial depth, under the station
   ids seis uses, NET.STA.LOC, in the order of their first pick), PyOcto's own transverse Mercator
   projection centred on them (get_crs), seis's search volume (the projected stations' extent and
   20 km, depth 0-30 km), the 0D model of 6,000 and 6,000/1.73 m/s with seis's default tolerance of
   2 s, the study's minimum pick counts (seis asks for no
   station with both a P and an S pick, so PyOcto is told 0), and time_before computed as seis computes it (the longest S
   travel time from a 9 x 9 x 5 grid of the volume to a station, plus the tolerance). seis runs
   again with seis.associate.octo.legacy, which has PyOcto's errors.
2. Location: Hypoinverse 1.41 (hyp2000) through seis.test.reference.hypoinverse, on seis's Octo
   events, the inventory and the model. The study's model has 61
   layers and Hypoinverse holds 20, so the oracle is hyp2000 rebuilt with NLYR=64
   (scripts/41_build_hyp2000.sh); the reference wrapper's own 20-layer check is raised to match.
   The wrapper writes the model's velocities to 0.001 km/s, the picks to 0.01 s and the trial
   origins to 0.01 minutes and 0.01 s, as the original reads them. seis runs again with
   seis.locate.hypoinverse.legacy, and on the inputs exactly as the original read them. That last
   run is also compared with the original compiled in double precision with longer angle constants
   (41_), on the same files.
3. The chain: SeisBench's picks (results/oracle_picks.csv, scripts/40_oracle_seisbench.py),
   PyOcto and the rebuilt hyp2000, scored as scripts/02_catalog.py scores seis's catalog.
"""

from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import tempfile
import warnings

import numpy as np
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth

import seis
import seis.associate.octo as octo
import seis.io as sio
import seis.locate.hypoinverse as hypo
from seis.test.reference import hypoinverse as reference_hypo
from seis.test.reference import pyocto as reference_octo
from seis.test.reference.hypoinverse import formats as hypo_formats
from seis.test.reference._programs import program_path

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/ridgecrest-ml"
HYP2000 = STUDY / "build/hypoinverse/nlyr64"
DOUBLE = STUDY / "build/hypoinverse/double"
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")
if not all((d / "hyp2000").is_file() for d in (HYP2000, DOUBLE)):
    raise SystemExit("run scripts/41_build_hyp2000.sh first (SEIS_SOURCE: a seis checkout)")
pyocto = reference_octo.load()
if pyocto is None:
    raise SystemExit(f"install pyocto=={reference_octo.VERSION}, the oracle of Octo")
BASE = pd.Timestamp("2019-07-08")
VP, VS, TOLERANCE, PAD = 6000.0, 6000.0 / 1.73, 2.0, 20000.0
ZLIM = (0.0, 30000.0)
COUNTS = dict(min_picks=8, min_p_picks=4, min_s_picks=2)
PYOCTO_COUNTS = {k.replace("min_", "n_"): v for k, v in COUNTS.items()} | dict(n_p_and_s_picks=0)  # PyOcto's names
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- seis, as scripts/02_catalog.py ran it -------------------------------------------------------
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, parse_dates=["time"])
inv = seis.read_inventory(DATA / "stations.xml")
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=depth, vp=vp, vs=vp / 1.73)


def associate(table, legacy=False):
    program = octo.legacy if legacy else octo
    return program.associate(table, inv, velocity_p=VP, velocity_s=VS, depth_min=ZLIM[0], depth_max=ZLIM[1], **COUNTS).catalog


def locate(events, legacy=False):
    return (hypo.legacy if legacy else hypo).locate(events, inv, model).catalog


def hour(table):
    return table[(table.time >= BASE) & (table.time < BASE + pd.Timedelta(hours=1))]


events = associate(picks)
located = locate(events)
study = pd.read_csv(OUT / "catalog.csv", parse_dates=["time"])
mine = hour(located.origins.query("preferred"))[study.columns].sort_values("time").reset_index(drop=True)
assert len(mine) == len(study)
for c in study.columns:
    assert (mine[c].to_numpy() == study[c].to_numpy()).all(), c


# --- 1. Association: PyOcto ---------------------------------------------------------------------
def station_table(table):
    """The stations of the picks for PyOcto: one row per NET.STA.LOC in the order of first pick, at
    the coordinates of its channels in the hour (which agree), the elevation less burial depth."""
    oinv = obspy.read_inventory(DATA / "stations.xml")
    t0, t1 = obspy.UTCDateTime("2019-07-07T23:55"), obspy.UTCDateTime("2019-07-08T01:05")
    rows = {}
    for net in oinv:
        for sta in net:
            for cha in sta:
                if cha.start_date <= t0 and (cha.end_date is None or cha.end_date >= t1):
                    key = f"{net.code}.{sta.code}.{cha.location_code}"
                    rows.setdefault(key, set()).add((cha.latitude, cha.longitude, cha.elevation - (cha.depth or 0.0)))
    ids = (table.network + "." + table.station + "." + table.location).drop_duplicates().tolist()
    assert all(len(rows[i]) == 1 for i in ids), "channels of a station at different places"
    return pd.DataFrame([dict(id=i, **dict(zip(("latitude", "longitude", "elevation"), *rows[i]))) for i in ids])


def run_pyocto(table, epoch=False):
    """PyOcto on a pick table: events (with latitude, longitude, depth in m; time in seconds since
    1970) and assignments. Pick times go in as seconds since the first pick, as seis's Octo counts
    them, or with epoch=True as seconds since 1970, which a float resolves to 2.4e-7 s."""
    stations = station_table(table)
    crs = pyocto.OctoAssociator.get_crs(stations)
    stations = pyocto.OctoAssociator((0, 1), (0, 1), (0, 1), pyocto.VelocityModel0D(7, 4, 2), 1,
                                     crs=crs).transform_stations(stations.copy())
    xlim = (stations.x.min() - PAD / 1000, stations.x.max() + PAD / 1000)
    ylim = (stations.y.min() - PAD / 1000, stations.y.max() + PAD / 1000)
    zlim = (ZLIM[0] / 1000, ZLIM[1] / 1000)
    grid = np.meshgrid(np.linspace(*xlim, 9), np.linspace(*ylim, 9), np.linspace(*zlim, 5))
    gx, gy, gz = (g.ravel() for g in grid)
    longest = max(np.sqrt((gx - s.x) ** 2 + (gy - s.y) ** 2 + (gz - s.z) ** 2).max() for s in stations.itertuples())
    time_before = longest / (VS / 1000) + TOLERANCE
    config = dict(xlim=xlim, ylim=ylim, zlim=zlim, time_before=time_before, crs=crs, **PYOCTO_COUNTS)
    model0d = ("0d", VP / 1000, VS / 1000, TOLERANCE)
    ns = table.time.astype("int64").to_numpy()
    base = 0 if epoch else int(ns.min())
    pk = pd.DataFrame(dict(station=table.network + "." + table.station + "." + table.location,
                           phase=table.phase_hint, time=(ns - base) / 1e9))
    ev, assignments = reference_octo.associate(pk, stations, model0d, **config)
    associator = pyocto.OctoAssociator(velocity_model=pyocto.VelocityModel0D(*model0d[1:]), **config)
    ev = associator.transform_events(ev.copy())
    ev["depth_m"] = ev.z * 1000
    ev["origin_time"] = pd.to_datetime(np.round(ev.time.to_numpy() * 1e9).astype("int64") + base, unit="ns")
    return ev, assignments, dict(time_before_s=time_before, xlim_km=xlim, ylim_km=ylim, zlim_km=zlim,
                                 padding_km=PAD / 1000, velocity_model_0d=dict(vp_km_s=VP / 1000, vs_km_s=VS / 1000,
                                                                              tolerance_s=TOLERANCE), **PYOCTO_COUNTS)


def seis_groups(result, table):
    """Each seis event's input pick rows, origin and arrival residuals."""
    key = table.network + "." + table.station + "." + table.phase_hint + "." + table.time.astype("int64").astype(str)
    row = pd.Series(np.arange(len(table)), index=key.to_numpy())
    p = result.picks.drop_duplicates("resource_id")  # (a pick of two events is listed with each)
    pick_row = pd.Series(row.loc[(p.network + "." + p.station + "." + p.phase_hint + "."
                                  + p.time.astype("int64").astype(str)).to_numpy()].to_numpy(), index=p.resource_id)
    a = result.arrivals.assign(row=lambda d: pick_row.loc[d.pick_id].to_numpy())
    o = result.origins.query("preferred").set_index("event_id")
    out = {}
    for eid, g in a.groupby("event_id"):
        out[frozenset(g.row)] = dict(time=o.time[eid], latitude=o.latitude[eid], longitude=o.longitude[eid],
                                     depth=o.depth[eid], residuals=dict(zip(g.row, g.time_residual)))
    return out


def oracle_groups(ev, assignments):
    out = {}
    for idx, g in assignments.groupby("event_idx"):
        e = ev.set_index("idx").loc[idx]
        out[frozenset(g.pick_idx)] = dict(time=e.origin_time, latitude=e.latitude,
                                          longitude=e.longitude, depth=e.depth_m,
                                          residuals=dict(zip(g.pick_idx, g.residual)))
    return out


def compare_groups(mine, theirs):
    shared = mine.keys() & theirs.keys()
    rows = []
    for k in shared:
        a, b = mine[k], theirs[k]
        res = max(abs(a["residuals"][i] - b["residuals"][i]) for i in k)
        rows.append(dict(picks=len(k), time_s=abs((a["time"] - b["time"]).total_seconds()),
                         horizontal_m=gps2dist_azimuth(a["latitude"], a["longitude"], b["latitude"], b["longitude"])[0],
                         depth_m=abs(a["depth"] - b["depth"]), residual_s=res))
    d = pd.DataFrame(rows)
    return dict(events=len(mine), oracle_events=len(theirs), same_picks=len(shared),
                seis_only=len(mine.keys() - theirs.keys()), oracle_only=len(theirs.keys() - mine.keys()),
                largest_time_difference_s=d.time_s.max(), largest_horizontal_difference_m=d.horizontal_m.max(),
                largest_depth_difference_m=d.depth_m.max(), largest_residual_difference_s=d.residual_s.max()), d


oracle_events, oracle_assignments, oracle_setup = run_pyocto(picks)
theirs = oracle_groups(oracle_events, oracle_assignments)
legacy_events = associate(picks, legacy=True)
association = {}
for mode, result in (("default", events), ("legacy", legacy_events)):
    summary, per_event = compare_groups(seis_groups(result, picks), theirs)
    association[mode] = summary
# The same, with PyOcto given seconds since 1970: what float seconds since 1970 change.
association["legacy, PyOcto given seconds since 1970"] = compare_groups(
    seis_groups(legacy_events, picks), oracle_groups(*run_pyocto(picks, epoch=True)[:2]))[0]
# PORTING.md's differential-test limits (default mode: the number of events within 1 %, at least
# 95 % of them with the same picks, those within 1e-6 s and km; in legacy mode every event
# has the same picks, and the same 1e-6 holds).
for mode, x in association.items():
    legacy = mode.startswith("legacy")
    n = max(x["events"], x["oracle_events"])
    x["limits"] = {
        "event count": dict(tolerance=max(1, n // 100), observed=abs(x["events"] - x["oracle_events"])),
        "events with the same picks": dict(tolerance=n if legacy else 0.95 * n, observed=x["same_picks"]),
        "origin time, s": dict(tolerance=1e-6, observed=x["largest_time_difference_s"]),
        "epicentre, m": dict(tolerance=1e-3, observed=x["largest_horizontal_difference_m"]),
        "depth, m": dict(tolerance=1e-3, observed=x["largest_depth_difference_m"]),
        "residual, s": dict(tolerance=1e-6, observed=x["largest_residual_difference_s"])}
    for k, v in x["limits"].items():
        v["met"] = bool(v["observed"] >= v["tolerance"]) if k == "events with the same picks" else bool(
            v["observed"] <= v["tolerance"])
association["setup"] = oracle_setup
oracle_events.to_csv(OUT / "oracle_octo_events.csv", index=False)


# --- 2. Location: Hypoinverse 1.41 with room for 61 layers ---------------------------------------
def run_hyp2000(catalog, workdir=None, build=HYP2000):
    """The reference wrapper with a rebuilt hyp2000 first on its path."""
    saved = os.environ.get("SEIS_BIN_DIR", ""), hypo_formats.MAX_CRH_LAYERS
    os.environ["SEIS_BIN_DIR"] = os.pathsep.join([str(build), saved[0]])
    hypo_formats.MAX_CRH_LAYERS = 64
    try:
        assert program_path("hyp2000").resolve().parent == build.resolve()
        return reference_hypo.locate(catalog, inv, model, workdir=workdir)
    finally:
        os.environ["SEIS_BIN_DIR"], hypo_formats.MAX_CRH_LAYERS = saved


def origins(result, workdir=None):
    """The preferred origins of a catalog, with the weighted counts of the port's differential tests
    (PORTING.md for Hypoinverse): readings, and S readings, with final weights above 0.1. seis's from
    its arrivals' final weights (the catalog's used_phase_count counts every positive weight); the
    original's, with its `workdir`, from its archive's summary lines (NWR and NWS), since the archive
    prints the weights to 0.01."""
    o = result.origins.query("preferred").set_index("event_id")
    hy = o.method_id.eq("smi:local/seis/method/hypoinverse")
    if workdir is None:
        a = result.arrivals[result.arrivals.origin_id.isin(o.resource_id)]
        w = a.time_weight > 0.1
        counts = pd.DataFrame(dict(weighted=w.groupby(a.event_id).sum(),
                                   weighted_s=(w & a.phase.eq("S")).groupby(a.event_id).sum()))
    else:
        ids = events.events.event_id.to_numpy()
        x = hypo.io.read_archive(Path(workdir) / "seis.arc")
        counts = pd.DataFrame(dict(weighted=x["header_n_weighted"], weighted_s=x["header_n_s_weighted"]),
                              index=ids[x["header_event_id"] - 1])
    return o.assign(located=hy).join(counts.astype(float))


def first_iterations(workdir):
    """From hyp2000's print file, by event row: its first iteration's hypocentre (latitude, longitude
    in degrees, model depth in km)."""
    iteration = re.compile(r"^\s*(\d+)\s+-?[\d.]+\s+(\d+)\s+([\d.]+)\s+(\d+)W\s*([\d.]+)\s+(-?[\d.]+)\s")
    first, event = {}, None
    for line in (Path(workdir) / "seis.prt").read_text().splitlines():
        m = re.search(r"SEQUENCE NO\.\s+\d+, ID NO\.\s+(\d+)", line)
        if m:
            event = int(m[1]) - 1
            continue
        m = iteration.match(line)
        if m and event is not None and m[1] == "1" and event not in first:
            first[event] = (int(m[2]) + float(m[3]) / 60, -(int(m[4]) + float(m[5]) / 60), float(m[6]))
        if line.startswith(" NSTA NPHS"):
            event = None
    return first


def compare_locations(x, y, legacy):
    """Per event, x against the oracle y, with the port's differential-test tolerances
    (PORTING.md for Hypoinverse, "Differential tests")."""
    m = x.join(y, rsuffix="_oracle", how="inner")
    both = m.located & m.located_oracle
    rows = pd.DataFrame(dict(
        located=m.located, located_oracle=m.located_oracle,
        epicentre_km=[gps2dist_azimuth(a, b, c, d)[0] / 1000 for a, b, c, d in
                      zip(m.latitude, m.longitude, m.latitude_oracle, m.longitude_oracle)],
        depth_km=(m.depth - m.depth_oracle).abs() / 1000,
        time_s=(m.time - m.time_oracle).dt.total_seconds().abs(),
        rms_s=(m.standard_error - m.standard_error_oracle).abs(),
        weighted=(m.weighted - m.weighted_oracle).abs(), weighted_s=(m.weighted_s - m.weighted_s_oracle).abs()),
        index=m.index)
    # depth below sea level: 0.1 km, plus 0.005 km and the datum's tolerance (0.5 m, legacy 0)
    tol = dict(epicentre_km=0.05 if legacy else 0.1, depth_km=0.1 + 0.005 + (0 if legacy else 0.0005),
               time_s=0.01 if legacy else 0.015, rms_s=0.006, weighted=1 if legacy else 2,
               weighted_s=1 if legacy else 2)
    within = np.logical_and.reduce([rows[k] <= t + 1e-12 for k, t in tol.items()])
    rows["within"] = within & both
    # the same as the original prints it: epicentre to 0.01 minutes, depth to 0.01 km, time to 0.01 s
    # (the original's values lie on that grid, so seis's round to them within half a unit)
    rows["identical_to_the_print"] = both & np.logical_and.reduce([
        ((m.latitude - m.latitude_oracle).abs() * 60 < 0.005).to_numpy(),
        ((m.longitude - m.longitude_oracle).abs() * 60 < 0.005).to_numpy(),
        (rows.depth_km < 0.005).to_numpy(), (rows.time_s < 0.005).to_numpy()])
    return rows, dict(events=len(m), located_by_both=int(both.sum()), within_all=int(rows.within.sum()),
                      identical_to_the_print=int(rows.identical_to_the_print.sum()),
                      tolerances=tol, largest={k: float(rows.loc[both, k].max()) for k in tol},
                      median={k: float(rows.loc[both, k].median()) for k in tol})


def on_original_inputs(wd, legacy):
    """seis on the station, phase and model files the original read (velocities to 0.001 km/s, picks
    to 0.01 s, trials to 0.01 minutes), as origins."""
    files = hypo.io.read_inputs(wd / "seis.sta", wd / "seis.phs")
    # seis starts where hyp2000 started: the file's trials are its first iteration's hypocentres, as
    # printed (0.01 minute, 0.01 km)
    first, trials = first_iterations(wd), hypo.io.read_archive(wd / "seis.phs")
    first = np.array([first[e] for e in range(len(events.events))])
    for k, (name, unit, half) in enumerate((("latitude", 1, 0.0051 / 60), ("longitude", 1, 0.0051 / 60), ("depth", 1000, 0.0051))):
        assert np.allclose(trials[f"header_{name}"] / unit, first[:, k], rtol=0, atol=half), name
    if legacy:
        out = hypo.legacy.locate(**files, velocity_model=wd / "seis_p.crh", s_velocity_model=wd / "seis_s.crh")
    else:
        rounded = seis.LayeredModel(depth_min=depth, vp=vp.round(), vs=(vp / 1.73).round())
        out = hypo.locate(**files, velocity_model=rounded)
    result = origins(out.catalog)
    return result.set_index(events.events.event_id.to_numpy()[result.index.astype(int) - 1])


with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp_double:
    oracle_located = run_hyp2000(events, workdir=tmp)
    theirs_o = origins(oracle_located, tmp)
    # the original in double precision, on the same files
    theirs_double = origins(run_hyp2000(events, workdir=tmp_double, build=DOUBLE), tmp_double)
    for name in ("seis.sta", "seis.phs", "seis_p.crh", "seis_s.crh"):
        assert (Path(tmp) / name).read_bytes() == (Path(tmp_double) / name).read_bytes(), name
    runs = {"as run": origins(located), "legacy": origins(locate(events, legacy=True)),
            "on the original's inputs": on_original_inputs(Path(tmp), False),
            "on the original's inputs, legacy": on_original_inputs(Path(tmp), True)}
    # the phase file's trials are the Octo origins, in the order of the events
    header = [x for x in (Path(tmp) / "seis.phs").read_text().splitlines() if x[:1].isdigit()]
    assert len(header) == len(events.events)
location, per_event = {}, []
for mode, x in runs.items():
    rows, location[mode] = compare_locations(x, theirs_o, "legacy" in mode)
    per_event.append(rows.assign(mode=mode))
mode = "on the original's inputs, legacy, against the original in double precision"
rows, location[mode] = compare_locations(runs["on the original's inputs, legacy"], theirs_double, True)
per_event.append(rows.assign(mode=mode))
pd.concat(per_event).to_csv(OUT / "oracle_locations.csv")

# Raising NLYR changes nothing else: on the model's top 20 layers, the build of seis's
# scripts/build_reference.sh, the unchanged sources built by 41_ and the rebuild with NLYR=64 write
# the same archive.
top20 = seis.LayeredModel(depth_min=depth[:20], vp=vp[:20], vs=vp[:20] / 1.73)


def archive(binary_dir, catalog, short):
    saved = os.environ.get("SEIS_BIN_DIR", "")
    os.environ["SEIS_BIN_DIR"] = str(binary_dir)
    try:
        # the build in binary_dir, not the package's own bin, which the wrapper also searches
        assert program_path("hyp2000").resolve().parent == Path(binary_dir).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            reference_hypo.locate(catalog, inv, short, workdir=tmp)
            return (Path(tmp) / "seis.arc").read_bytes()
    finally:
        os.environ["SEIS_BIN_DIR"] = saved


stock = Path(os.environ["SEIS_BIN_DIR"].split(os.pathsep)[0])
builds = dict(build_reference_sh=stock, nlyr20=HYP2000.parent / "nlyr20", nlyr64=HYP2000)
archives = {name: archive(d, events, top20) for name, d in builds.items()}
location["setup"] = dict(model_layers=len(depth), nlyr_stock=20, nlyr_rebuild=64,
                         print_precision=dict(model_km_s=0.001, picks_s=0.01, trial_minutes=0.01, trial_time_s=0.01))
location["rebuild_check"] = dict(
    model="the study's model cut to its top 20 layers", builds=list(archives),
    same_archive=len(set(archives.values())) == 1,
    archive=dict(sha256=hashlib.sha256(archives["nlyr64"]).hexdigest(), bytes=len(archives["nlyr64"])),
    binary_sha256={name: hashlib.sha256((d / "hyp2000").read_bytes()).hexdigest() for name, d in builds.items()},
    compiler=subprocess.run([os.environ.get("FC", "gfortran"), "--version"], capture_output=True, text=True,
                            check=True).stdout.splitlines()[0])
assert location["rebuild_check"]["same_archive"]


# --- 3. The chain of oracles, scored as scripts/02_catalog.py scores seis -----------------------
def oracle_catalog(table, ev, assignments):
    """PyOcto's events as an ObsPy catalog of picks, origins and arrivals, for hyp2000."""
    cat = obspy.Catalog()
    for idx, g in assignments.groupby("event_idx"):
        e = ev.set_index("idx").loc[idx]
        event = obspy.core.event.Event()
        arrivals = []
        for i in g.pick_idx:
            r = table.iloc[i]
            pk = obspy.core.event.Pick(time=obspy.UTCDateTime(ns=int(r.time.value)), phase_hint=r.phase_hint,
                                       waveform_id=obspy.core.event.WaveformStreamID(r.network, r.station,
                                                                                      r.location, r.channel),
                                       evaluation_mode="automatic")
            event.picks.append(pk)
            arrivals.append(obspy.core.event.Arrival(pick_id=pk.resource_id, phase=r.phase_hint))
        origin = obspy.core.event.Origin(time=obspy.UTCDateTime(ns=int(e.origin_time.value)), latitude=e.latitude,
                                         longitude=e.longitude, depth=e.depth_m, arrivals=arrivals)
        event.origins.append(origin)
        event.preferred_origin_id = origin.resource_id
        cat.append(event)
    return cat


chain_picks = pd.read_csv(OUT / "oracle_picks.csv", keep_default_na=False, parse_dates=["time"])
chain_picks["channel"] = ""
chain_picks = chain_picks.sort_values("time", kind="stable", ignore_index=True)
chain_events, chain_assignments, _ = run_pyocto(chain_picks)


def phase_file(workdir):
    """The events of the phase file hyp2000 read: the header, and the readings without the channel."""
    out = []
    for line in (Path(workdir) / "seis.phs").read_text().splitlines():
        if line[:1].isdigit():
            out.append((line, []))
        elif line[:1].isalpha():
            out[-1][1].append(line[:9] + line[13:])
    return out


with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as again:
    chain = run_hyp2000(oracle_catalog(chain_picks, chain_events, chain_assignments), workdir=tmp)
    run_hyp2000(events, workdir=again)  # the run of section 2: the same readings in another order
    ours, theirs = phase_file(again), phase_file(tmp)
    apart = np.abs(np.subtract(*(hypo.io.read_archive(Path(d) / "seis.arc")["header_depth"] for d in (again, tmp))))
reading_order = dict(
    events=len(theirs), same_headers=sum(a[0] == b[0] for a, b in zip(ours, theirs, strict=True)),
    same_readings=sum(sorted(a[1]) == sorted(b[1]) for a, b in zip(ours, theirs, strict=True)),
    same_order=sum(a[1] == b[1] for a, b in zip(ours, theirs, strict=True)),
    other_depths=int((apart > 0).sum()), largest_depth_difference_m=float(apart.max()))
chain_origins = pd.DataFrame([dict(time=pd.Timestamp(o.time.ns), latitude=o.latitude, longitude=o.longitude,
                                   depth=o.depth, method=str(o.method_id))
                              for o in (e.preferred_origin() for e in chain)])
chain_catalog = hour(chain_origins).sort_values("time").reset_index(drop=True)
chain_catalog.to_csv(OUT / "oracle_catalog.csv", index=False)


def match(ref, test, window, keys):
    """scripts/02_catalog.py's match: greedily take the smallest available absolute time difference."""
    a = ref.reset_index(drop=True)
    b = test.reset_index(drop=True)
    candidates = (a[keys + ["time"]].reset_index().merge(
        b[keys + ["time"]].reset_index(), on=keys or None, how="inner" if keys else "cross", suffixes=("_a", "_b")))
    dt = (candidates.time_b - candidates.time_a).dt.total_seconds()
    choices = candidates.assign(diff=dt.abs()).query("diff<=@window").sort_values("diff", kind="stable")
    pairs, taken = {}, set()
    for r in choices.itertuples():
        if r.index_a not in pairs and r.index_b not in taken:
            pairs[r.index_a] = r.index_b
            taken.add(r.index_b)
    joint = a.join(pd.Series(pairs, name="other")).join(b.add_prefix("new_"), on="other")
    joint["dt"] = (joint.new_time - joint.time).dt.total_seconds()
    return joint


def match_near(ref, test, window, max_km):
    """scripts/02_catalog.py's match_near: one-to-one on time, only pairs within max_km."""
    a = ref.reset_index(drop=True)
    b = test.reset_index(drop=True)
    c = a[["time", "latitude", "longitude"]].reset_index().merge(
        b[["time", "latitude", "longitude"]].reset_index(), how="cross", suffixes=("_a", "_b"))
    c["diff"] = (c.time_b - c.time_a).dt.total_seconds().abs()
    c = c[c["diff"] <= window]
    c["km"] = [gps2dist_azimuth(r.latitude_a, r.longitude_a, r.latitude_b, r.longitude_b)[0] / 1000
               for r in c.itertuples()]
    pairs, taken = {}, set()
    for r in c[c.km <= max_km].sort_values("diff", kind="stable").itertuples():
        if r.index_a not in pairs and r.index_b not in taken:
            pairs[r.index_a] = r.index_b
            taken.add(r.index_b)
    return len(pairs)


scsn = []
for event in seis.core.to_catalog(sio.read_events(DATA / "scsn_catalog.xml")):
    o = event.preferred_origin()
    if gps2dist_azimuth(o.latitude, o.longitude, 35.705, -117.504)[0] <= 50000:
        scsn.append(dict(time=pd.Timestamp(o.time.ns), latitude=o.latitude, longitude=o.longitude, depth=o.depth,
                         magnitude=event.preferred_magnitude().mag))
gamma = pd.read_csv(DATA / "osf/catalog_gamma.csv", sep="\t", parse_dates=["time"]).rename(
    columns={"depth(m)": "depth"})
refs = {"SCSN": pd.DataFrame(scsn), "GaMMA": hour(gamma)}


def scores(catalog):
    """The study's catalog numbers (scripts/02_catalog.py, results/summary.json) of a catalog."""
    out = dict(local=len(catalog), six_minutes=int((catalog.time < BASE + pd.Timedelta(minutes=6)).sum()),
               above_sea_level=int((catalog.depth < 0).sum()),
               within_radius=int(sum(gps2dist_azimuth(35.705, -117.504, r.latitude, r.longitude)[0] <= 50000
                                     for r in catalog.itertuples())))
    for name, ref in refs.items():
        pairs = match(ref[["time", "latitude", "longitude", "depth", "magnitude"]], catalog, 5, [])
        pairs["horizontal_km"] = [gps2dist_azimuth(r.latitude, r.longitude, r.new_latitude, r.new_longitude)[0] / 1000
                                  if pd.notna(r.dt) else np.nan for r in pairs.itertuples()]
        pairs["depth_km"] = (pairs.new_depth - pairs.depth) / 1000
        out[name] = dict(matched=int(pairs.dt.count()), total=len(ref), near_matched=match_near(ref, catalog, 2, 10),
                         farther_than_10km=int((pairs.horizontal_km > 10).sum()),
                         median=pairs[["horizontal_km", "depth_km", "dt"]].abs().median().to_dict(),
                         early=int(pairs[pairs.time < BASE + pd.Timedelta(minutes=6)].dt.count()))
        if name == "SCSN":
            out[name]["quartiles"] = {k: pairs[k].abs().quantile([0.25, 0.5, 0.75]).tolist()
                                      for k in ("horizontal_km", "depth_km", "dt")}
    return out


seis_catalog = pd.read_csv(OUT / "catalog.csv", parse_dates=["time"])
summary = json.loads((OUT / "summary.json").read_text())
chain_scores = dict(seis=scores(seis_catalog), oracles=scores(chain_catalog),
                    oracle_events=len(chain_events), reading_order=reading_order, oracle_hypoinverse_located=int(
                        chain_origins.method.str.contains("hypoinverse").sum()))
for k in ("local", "six_minutes", "above_sea_level", "within_radius"):
    assert chain_scores["seis"][k] == summary[k], k
for name in refs:
    assert chain_scores["seis"][name]["matched"] == summary[name]["matched"], name
    assert chain_scores["seis"][name]["near_matched"] == summary[name]["near_matched"], name


def verdicts(s):
    """The criteria of results/acceptance.json (scripts/02_catalog.py) scored on a chain's numbers:
    criterion -> (limit, observed, met). The time-and-distance recall is summary.json's near_verdict."""
    out = {}
    for name, limit in (("SCSN", 0.85), ("GaMMA", 0.61)):
        recall = s[name]["matched"] / s[name]["total"]
        out[f"{name} event recall"] = (f"≥{limit}", recall, recall >= limit)
        near = s[name]["near_matched"] / s[name]["total"]
        out[f"{name} event recall within 2 s and 10 km"] = (f"≥{limit}", near, near >= limit)
    for key, limit, unit in (("horizontal_km", 2.6, "km"), ("depth_km", 6.35, "km"), ("dt", 0.68, "s")):
        value = s["SCSN"]["median"][key]
        out[f"Median absolute {key}"] = (f"≤{limit} {unit}", value, value <= limit)
    out["Early SCSN detections"] = ("2", s["SCSN"]["early"], s["SCSN"]["early"] == 2)
    return out


accepted = {x["criterion"]: x for x in json.loads((OUT / "acceptance.json").read_text())}
mine_v, theirs_v = verdicts(chain_scores["seis"]), verdicts(chain_scores["oracles"])
same_picks = json.loads((OUT / "oracle_seisbench.json").read_text())["same_picks"]
chain_scores["acceptance"] = []
for criterion, row in accepted.items():
    if criterion in mine_v:  # seis's verdicts recomputed here are acceptance.json's
        limit, observed, met = mine_v[criterion]
        assert (limit, met) == (row["limit"], row["verdict"] == "met"), criterion
        limit, observed, met = theirs_v[criterion]
        basis = "scored on the chain's catalog"
    else:  # the pick criteria: the chain's picks are SeisBench's, which are seis's
        assert same_picks and criterion in {"SCSN pick recall", "SCSN median |Δt|", "OSF pick recall",
                                                 "OSF median |Δt|"}, criterion
        observed, met, basis = row["observed"], row["verdict"] == "met", "the picks are the same"
    chain_scores["acceptance"].append(dict(criterion=criterion, limit=row["limit"], seis=row["observed"],
                                           seis_verdict=row["verdict"], oracles=observed,
                                           oracles_verdict="met" if met else "missed", basis=basis))
for criterion in ("SCSN", "GaMMA"):
    limit, observed, met = mine_v[f"{criterion} event recall within 2 s and 10 km"]
    assert met == (summary[criterion]["near_verdict"] == "met"), criterion
    limit, observed, met = theirs_v[f"{criterion} event recall within 2 s and 10 km"]
    chain_scores["acceptance"].append(dict(
        criterion=f"{criterion} event recall within 2 s and 10 km", limit=limit,
        seis=summary[criterion]["near_recall"], seis_verdict=summary[criterion]["near_verdict"], oracles=observed,
        oracles_verdict="met" if met else "missed", basis="scored on the chain's catalog"))
chain_scores["same_verdicts"] = all(x["seis_verdict"] == x["oracles_verdict"] for x in chain_scores["acceptance"])
save("oracle_association", association)
save("oracle_location", location)
save("oracle_chain", chain_scores)
print(json.dumps(dict(association=association, location=location, chain=chain_scores), indent=1,
                 default=float)[-6000:])
