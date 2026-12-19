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
   2 s, the study's minimum pick counts, and time_before computed as seis computes it (the longest S
   travel time from a 9 x 9 x 5 grid of the volume to a station, plus the tolerance). seis runs
   again with legacy_pyocto=True, which reverts its deviations 1 and 2.
2. Location: Hypoinverse 1.41 (hyp2000) through seis.test.reference.hypoinverse, on seis's Octo
   events, the inventory and the model, with use_catalog_trial=True. The study's model has 61
   layers and Hypoinverse holds 20, so the oracle is hyp2000 rebuilt with NLYR=64
   (scripts/41_build_hyp2000.sh); the reference wrapper's own 20-layer check is raised to match.
   The wrapper writes the model to the CRH format's 0.01 km/s, the picks to 0.01 s and the trial
   origins to 0.01 minutes and 0.01 s, as the original reads them. seis runs again with
   legacy_hypoinverse141=True, and on the inputs exactly as the original read them, to isolate
   the format's rounding from the port. How well the original reproduces itself: its trial
   epicentres moved by one unit of their print (0.01 minutes north, south, east and west), and a
   restart from its own solutions; seis on the same moved inputs; and both on the model cut to the
   20 layers that the unchanged hyp2000 holds. The CRH format's 0.01 km/s gives adjacent layers
   equal velocities; both programs once more on CRH files without such ties (the ties merged, and
   the velocities to 0.001 km/s), the original's own spread on them included.
3. The chain: SeisBench's picks (results/oracle_picks.csv, scripts/40_oracle_seisbench.py),
   PyOcto and the rebuilt hyp2000, scored as scripts/02_catalog.py scores seis's catalog.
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
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth

import seis
import seis.associate.octo as octo
import seis.io as sio
import seis.locate.hypoinverse as hypo
from seis.core import velocity
from seis.test.reference import hypoinverse as reference_hypo
from seis.test.reference import pyocto as reference_octo
from seis.core.tables import EventTables
from seis.test.reference.hypoinverse import formats as hypo_formats
from seis.test.reference._programs import program_path

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/ridgecrest-ml"
HYP2000 = STUDY / "build/hypoinverse/nlyr64"
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")
if not (HYP2000 / "hyp2000").is_file():
    raise SystemExit("run scripts/41_build_hyp2000.sh first (SEIS_SOURCE: a seis checkout)")
pyocto = reference_octo.load()
if pyocto is None:
    raise SystemExit(f"install pyocto=={reference_octo.VERSION}, the oracle of Octo")
BASE = pd.Timestamp("2019-07-08")
VP, VS, TOLERANCE, PAD = 6000.0, 6000.0 / 1.73, 2.0, 20000.0
ZLIM = (0.0, 30000.0)
COUNTS = dict(n_picks=8, n_p_picks=4, n_s_picks=2, n_p_and_s_picks=2)
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- seis, as scripts/02_catalog.py ran it -------------------------------------------------------
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, parse_dates=["time"])
inv = seis.read_inventory(DATA / "stations.xml")
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(depth, vp, vp / 1.73)


def associate(table, legacy=False):
    return octo.associate(table, inv, (VP, VS), zlim=ZLIM, **COUNTS, legacy_pyocto=legacy)


def locate(events, legacy=False):
    return hypo.locate(events, inv, model, use_catalog_trial=True, legacy_hypoinverse141=legacy)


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
    config = dict(xlim=xlim, ylim=ylim, zlim=zlim, time_before=time_before, crs=crs, **COUNTS)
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
                                                                              tolerance_s=TOLERANCE), **COUNTS)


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
for mode, result in (("default", events), ("legacy_pyocto", legacy_events)):
    summary, per_event = compare_groups(seis_groups(result, picks), theirs)
    association[mode] = summary
# The same, with PyOcto given seconds since 1970: what float seconds since 1970 change.
association["legacy_pyocto, PyOcto given seconds since 1970"] = compare_groups(
    seis_groups(legacy_events, picks), oracle_groups(*run_pyocto(picks, epoch=True)[:2]))[0]
# PORTING.md's differential-test limits (default mode: the number of events within 1 %, at least
# 95 % of them with the same picks, those within 1e-6 s and km; legacy mode: bit-identical, here
# within the same 1e-6 for the run on seconds since 1970).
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
wrapper = sys.modules[reference_hypo.locate.__module__]  # where the wrapper looks up write_crh


def run_hyp2000(catalog, workdir=None, velocity_model=None, crh=None):
    """The reference wrapper with the rebuilt hyp2000 first on its path; crh, if given, writes the
    CRH files in place of the wrapper's write_crh."""
    saved = os.environ.get("SEIS_BIN_DIR", ""), hypo_formats.MAX_CRH_LAYERS, wrapper.write_crh
    os.environ["SEIS_BIN_DIR"] = os.pathsep.join([str(HYP2000), saved[0]])
    hypo_formats.MAX_CRH_LAYERS = 64
    wrapper.write_crh = crh or saved[2]
    try:
        assert program_path("hyp2000").resolve().parent == HYP2000.resolve()
        return reference_hypo.locate(catalog, inv, model if velocity_model is None else velocity_model,
                                     use_catalog_trial=True, workdir=workdir)
    finally:
        os.environ["SEIS_BIN_DIR"], hypo_formats.MAX_CRH_LAYERS, wrapper.write_crh = saved


def crh_ties_merged(path, model, wave="P"):
    """The wrapper's CRH file (velocities to 0.01 km/s) without the layers whose velocity, so
    rounded, equals the one above: the model seis's read_crh makes of the wrapper's file."""
    hypo_formats.write_crh(path, model, wave)
    head, *layers = Path(path).read_text().splitlines()
    kept = [x for k, x in enumerate(layers) if k == 0 or x[:5] != layers[k - 1][:5]]
    Path(path).write_text("\n".join([head, *kept]) + "\n")


def crh_three_decimals(path, model, wave="P"):
    """The wrapper's CRH file with the velocities to 0.001 km/s: F5.2 reads an explicit decimal
    point, and a velocity below 10 km/s fits its five columns with three decimals."""
    hypo_formats.write_crh(path, model, wave)
    vel = hypo_formats.km_model(model)["vp" if wave.upper() == "P" else "vs"].values
    head, *layers = Path(path).read_text().splitlines()
    assert len(layers) == len(vel) and (vel < 10).all()
    Path(path).write_text("\n".join([head, *(f"{v:5.3f}{x[5:]}" for v, x in zip(vel, layers))]) + "\n")


def ties(path):
    """The CRH layers (top and next top, km) whose velocity equals the next layer's. hyp2000's
    HYTRH takes the square root of the difference of their squared velocities (SQT) and divides by
    it, so for a source in such a layer its crossover distance is NaN and it never tries the direct
    ray; seis's read_crh merges the two layers into one."""
    layers = [x for x in Path(path).read_text().splitlines()[1:] if x.strip()]
    return [(float(a[5:10]), float(b[5:10])) for a, b in zip(layers, layers[1:]) if float(a[:5]) == float(b[:5])]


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
        counts["iterations"] = np.nan  # (the catalog does not record seis's stop iteration)
    else:
        ids = events.events.event_id.to_numpy()
        counts = pd.DataFrame([dict(event_id=ids[x.event_id - 1], weighted=x.n_phases, weighted_s=x.n_s)
                               for x in hypo_formats.read_archive(Path(workdir) / "seis.arc")]).set_index("event_id")
        stop = print_file(workdir)[0]
        counts["iterations"] = pd.Series({ids[k]: v for k, v in stop.items()})
    return o.assign(located=hy).join(counts.astype(float))


def print_file(workdir):
    """From hyp2000's print file, by event row: the iteration it stopped at (ITR, under its NSTA NPHS
    heading), its first iteration's hypocentre (latitude, longitude in degrees, model depth in km)
    and the model depths (km) of all its iterations."""
    lines = (Path(workdir) / "seis.prt").read_text().splitlines()
    iteration = re.compile(r"^\s*(\d+)\s+-?[\d.]+\s+(\d+)\s+([\d.]+)\s+(\d+)W\s*([\d.]+)\s+(-?[\d.]+)\s")
    stop, first, depths, event = {}, {}, {}, None
    for i, line in enumerate(lines):
        m = re.search(r"SEQUENCE NO\.\s+\d+, ID NO\.\s+(\d+)", line)
        if m:
            event = int(m[1]) - 1
            continue
        m = iteration.match(line)
        if m and event is not None:
            depths.setdefault(event, []).append(float(m[6]))
            if m[1] == "1" and event not in first:
                first[event] = (int(m[2]) + float(m[3]) / 60, -(int(m[4]) + float(m[5]) / 60), float(m[6]))
        if line.startswith(" NSTA NPHS") and event is not None:
            stop[event] = int(lines[i + 1].split()[5])
            event = None
    return stop, first, depths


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
    # where both stopped iterating (hyp2000's ITR; seis's iterations, where it reports them)
    rows["iterations"], rows["iterations_oracle"] = m.iterations, m.iterations_oracle
    known = both & m.iterations.notna() & m.iterations_oracle.notna()
    same = known & (m.iterations == m.iterations_oracle)
    stops = None if not known.any() else dict(
        events=int(known.sum()), same_stop_iteration=int(same.sum()),
        within_tolerance_same_stop=int((rows.within & same).sum()),
        within_tolerance_other_stop=int((rows.within & known & ~same).sum()),
        outside_tolerance_same_stop=int((~rows.within & same).sum()),
        outside_tolerance_other_stop=int((~rows.within & known & ~same).sum()))
    return rows, dict(events=len(m), located_by_both=int(both.sum()), within_all=int(rows.within.sum()),
                      identical_to_the_print=int(rows.identical_to_the_print.sum()),
                      tolerances=tol, largest={k: float(rows.loc[both, k].max()) for k in tol},
                      median={k: float(rows.loc[both, k].median()) for k in tol}, stop_iterations=stops)


trials_checked = {}


def on_original_inputs(wd, legacy, name=None):
    """seis on the station, phase and model files the original read (the reference wrapper's
    command file: header trials, ZTR 5, MIN 4, ERR 0.1, SAL with the S model), as origins."""
    data, _ = hypo.io.read_inputs(wd / "seis.sta", wd / "seis.phs", trials="header")
    _, p_model = hypo.io.read_crh(wd / "seis_p.crh")
    _, s_model = hypo.io.read_crh(wd / "seis_s.crh")
    out = hypo.locate_arrays(**data, p_model=p_model, s_model=s_model, trial_depth=5000, min_stations=4,
                             reading_error=0.1, legacy_hypoinverse141=legacy)
    # n_weighted counts the final weights above 0.1, which origins() counts in seis's catalogs
    above = np.add.reduceat((out["pick_weight"] > 0.1).astype(int), data["event_offsets"][:-1])
    assert np.array_equal(above, out["n_weighted"])
    # seis starts where hyp2000 started: the header's trials are its first iteration's hypocentres, as
    # printed (0.01 minute, 0.01 km), and the models are the CRH files it read (velocities to 0.01 km/s)
    first = print_file(wd)[1]
    k = np.array(sorted(first))
    same = (np.isclose(data["trial_latitude"][k], [first[e][0] for e in k], rtol=0, atol=0.0051 / 60)
            & np.isclose(data["trial_longitude"][k], [first[e][1] for e in k], rtol=0, atol=0.0051 / 60)
            & np.isclose(data["trial_model_depth"][k] / 1000, [first[e][2] for e in k], rtol=0, atol=0.0051))
    if name is not None:
        trials_checked[name] = dict(events=len(k), trial_is_first_iteration=int(same.sum()))
    return pd.DataFrame(dict(
        time=pd.to_datetime(np.round(out["origin_time"] * 1e6).astype("int64"), unit="us"),
        latitude=out["latitude"], longitude=out["longitude"], depth=out["depth"], standard_error=out["rms"],
        weighted=out["n_weighted"].astype(float), weighted_s=out["n_s_weighted"].astype(float),
        iterations=out["iterations"].astype(float), located=out["status"] == 0),
        index=events.events.event_id.to_numpy())


with tempfile.TemporaryDirectory() as tmp:
    oracle_located = run_hyp2000(events, workdir=tmp)
    theirs_o = origins(oracle_located, tmp)
    runs = {"as run": origins(located), "legacy_hypoinverse141": origins(locate(events, legacy=True)),
            "on the original's inputs": on_original_inputs(Path(tmp), False),
            "on the original's inputs, legacy_hypoinverse141": on_original_inputs(Path(tmp), True, "the study's trials")}
    assert trials_checked["the study's trials"]["trial_is_first_iteration"] == len(events.events)
    # the phase file's trials are the Octo origins, in the order of the events
    header = [x for x in (Path(tmp) / "seis.phs").read_text().splitlines() if x[:1].isdigit()]
    assert len(header) == len(events.events)
    stock_ties = {wave: ties(Path(tmp) / f"seis_{wave}.crh") for wave in ("p", "s")}
    stock_depths = print_file(tmp)[2]
location, per_event = {}, []
for mode, x in runs.items():
    rows, location[mode] = compare_locations(x, theirs_o, "legacy" in mode)
    per_event.append(rows.assign(mode=mode))
pd.concat(per_event).to_csv(OUT / "oracle_locations.csv")

# How well the original reproduces itself, on the same events: its trials moved by one unit of
# their print, 0.01 minutes, and a restart from its own solutions; seis on the inputs the moved
# runs read (legacy_hypoinverse141=True). Spread: per event, the largest change over the five.
def started_at(solution=None, north=0, east=0):
    """The Octo events with their trial origins replaced by a solution, or moved by whole units
    of 0.01 minutes (the wrapper rounds a trial to that unit, so the move is exact in the file)."""
    o = events.origins.copy().set_index("event_id")
    if solution is not None:
        for c in ("time", "latitude", "longitude", "depth"):
            o[c] = solution[c].reindex(o.index).to_numpy()
    o["latitude"] += north / 6000
    o["longitude"] += east / 6000
    return EventTables(**{**events.as_dict(), "origins": o.reset_index()})


variants = {f"trial {name}": dict(north=n, east=e) for name, n, e in
            (("0.01' north", 1, 0), ("0.01' south", -1, 0), ("0.01' east", 0, 1), ("0.01' west", 0, -1))}
variants["restart from its own solution"] = dict(solution=theirs_o)
same_inputs = runs["on the original's inputs, legacy_hypoinverse141"]
tol_keys = location["on the original's inputs, legacy_hypoinverse141"]["tolerances"]
self_agreement, spreads = {}, []
for name, kw in variants.items():
    with tempfile.TemporaryDirectory() as tmp:
        oracle_v = origins(run_hyp2000(started_at(**kw), workdir=tmp), tmp)
        seis_v = on_original_inputs(Path(tmp), True, name)
    rows_o, summary_o = compare_locations(oracle_v, theirs_o, True)
    rows_s, summary_s = compare_locations(seis_v, same_inputs, True)
    rows_x, summary_x = compare_locations(seis_v, oracle_v, True)
    self_agreement[name] = {"the original against itself": summary_o, "seis against itself": summary_s,
                            "seis against the original": summary_x}
    spreads.append(rows_o[list(tol_keys)])
spread = pd.concat(spreads).groupby(level=0).max().reindex(per_event[-1].index)
same = per_event[-1]  # seis on the original's inputs, legacy, against the original
tol = location["on the original's inputs, legacy_hypoinverse141"]["tolerances"]
assert set(spread.columns) == set(tol)
# per quantity: within its tolerance, or within the largest change of the original's own five runs
within_spread = np.logical_and.reduce(
    [(same[k] <= np.maximum(tol[k], spread[k]) + 1e-12).to_numpy() for k in spread.columns])
# and within the original's own largest change in epicentre, depth and time, tolerance aside
within_own = np.logical_and.reduce(
    [(same[k] <= spread[k] + 1e-12).to_numpy() for k in ("epicentre_km", "depth_km", "time_s")])
spread.add_prefix("oracle_spread_").join(same.drop(columns=["located", "located_oracle", "within"]).add_prefix(
    "seis_")).assign(within_tolerance=same.within, within_tolerance_or_spread=within_spread,
                     within_spread_epicentre_depth_time=within_own).to_csv(OUT / "oracle_location_spread.csv")
location["self_agreement"] = dict(
    note="each variant against the run it varies, with the legacy tolerances: the original against its "
         "run on the Octo trials, seis (on the inputs the variant's run read) against seis on the "
         "original's inputs; and seis against the original on the same variant",
    variants=self_agreement,
    seis_within_tolerance_or_the_originals_spread=dict(
        events=int(within_spread.sum()), of=len(same),
        outside_tolerance=int((~same.within).sum()),
        outside_tolerance_within_spread=int((within_spread & ~same.within.to_numpy()).sum()),
        outside_tolerance_within_spread_epicentre_depth_time=int((within_own & ~same.within.to_numpy()).sum()),
        largest_change_of_the_original={k: float(spread[k].max()) for k in spread.columns}))
# Which side fits its readings better where they differ: the RMS of each, the same within the
# original's print (0.01 s, so within 0.005 s).
outside = ~same.within
rms_seis, rms_oracle = same_inputs.standard_error[outside], theirs_o.standard_error.reindex(same.index)[outside]
location["self_agreement"]["rms_where_outside_tolerance"] = dict(
    events=int(outside.sum()), seis_lower=int((rms_seis < rms_oracle - .005).sum()),
    seis_higher=int((rms_seis > rms_oracle + .005).sum()),
    same_within_the_print=int(((rms_seis - rms_oracle).abs() <= .005).sum()))

# The tail without the rebuild: the model cut to the 20 layers the unchanged hyp2000 holds.
top20 = model.isel(depth=slice(0, 20))
with tempfile.TemporaryDirectory() as tmp:
    oracle_20 = origins(run_hyp2000(events, workdir=tmp, velocity_model=top20), tmp)
    seis_20 = on_original_inputs(Path(tmp), True, "top 20 layers")
location["top_20_layers"] = compare_locations(seis_20, oracle_20, True)[1]


# The equal velocities. The wrapper's CRH files round the velocities to 0.01 km/s, which gives
# adjacent layers of the study's model the same velocity (ties()). Which events' iterations in
# hyp2000 pass through such a layer (on the study's trials, as above); then both programs on CRH
# files without ties: the ties merged (the model seis's read_crh makes of the wrapper's files),
# and the velocities to 0.001 km/s. On each: seis (legacy and default) against the original, the
# original's own spread there (the same five variants, the restart from its solutions there), and
# where each stops iterating.
def visits(depths, bands):
    """Whether any of the printed depths (km, to 0.01) lies in one of the layers (top, next top):
    HYTRH puts a source in the layer whose top is the last at or above it."""
    return any(a <= z < b for z in depths for a, b in bands)


bands = stock_ties["p"] + stock_ties["s"]
visited = pd.Series({ids: visits(stock_depths.get(k, []), bands)
                     for k, ids in enumerate(events.events.event_id.to_numpy())}).reindex(same.index)
location["ties"] = dict(
    note="CRH layers (top, next top, km below the model top) whose velocity at 0.01 km/s equals the next "
         "layer's, in the wrapper's files; events whose iterations in hyp2000 (its print file, on the "
         "study's trials) reach a model depth in one of those layers, by the comparison of seis on the "
         "original's inputs (legacy) with the original",
    p=stock_ties["p"], s=stock_ties["s"],
    within_tolerance=dict(events=int(same.within.sum()), visited=int((visited & same.within).sum())),
    outside_tolerance=dict(events=int((~same.within).sum()), visited=int((visited & ~same.within).sum())))
tie_free, tie_free_rows = {}, []
for name, writer in (("ties merged", crh_ties_merged), ("velocities to 0.001 km/s", crh_three_decimals)):
    with tempfile.TemporaryDirectory() as tmp:
        oracle_t = origins(run_hyp2000(events, workdir=tmp, crh=writer), tmp)
        assert not any(ties(Path(tmp) / f"seis_{wave}.crh") for wave in ("p", "s"))
        seis_t = on_original_inputs(Path(tmp), True, name)
        seis_t_default = on_original_inputs(Path(tmp), False)
    rows_t, summary_t = compare_locations(seis_t, oracle_t, True)
    spreads_t, itself_t = [], {}
    for vname, kw in variants.items():
        with tempfile.TemporaryDirectory() as tmp:
            oracle_v = origins(run_hyp2000(started_at(**({"solution": oracle_t} if "solution" in kw else kw)),
                                           workdir=tmp, crh=writer), tmp)
        rows_v, itself_t[vname] = compare_locations(oracle_v, oracle_t, True)
        spreads_t.append(rows_v[list(tol_keys)])
    spread_t = pd.concat(spreads_t).groupby(level=0).max().reindex(rows_t.index)
    own_t = np.logical_and.reduce(
        [(rows_t[k] <= spread_t[k] + 1e-12).to_numpy() for k in ("epicentre_km", "depth_km", "time_s")])
    out_t, within_stock = ~rows_t.within, same.within.reindex(rows_t.index)
    tie_free[name] = dict(
        legacy_hypoinverse141=summary_t, default=compare_locations(seis_t_default, oracle_t, False)[1],
        the_original_against_itself=itself_t, outside_tolerance=int(out_t.sum()),
        outside_tolerance_within_spread_epicentre_depth_time=int((own_t & out_t).sum()),
        beyond_the_spread_largest={k: float(rows_t.loc[out_t & ~own_t, k].max()) for k in ("epicentre_km", "depth_km",
                                                                                             "time_s")},
        largest_change_of_the_original={k: float(spread_t[k].max()) for k in tol_keys},
        against_the_wrappers_files=dict(
            within_both=int((rows_t.within & within_stock).sum()),
            within_here_only=int((rows_t.within & ~within_stock).sum()),
            within_there_only=int((~rows_t.within & within_stock).sum()),
            outside_both=int((~rows_t.within & ~within_stock).sum())))
    tie_free_rows.append(rows_t.join(spread_t.add_prefix("oracle_spread_")).assign(
        files=name, within_spread_epicentre_depth_time=own_t, within_tolerance_on_the_wrappers_files=within_stock,
        visited_a_tie=visited))
location["tie_free"] = tie_free
pd.concat(tie_free_rows).to_csv(OUT / "oracle_location_tie_free.csv")


# Raising NLYR changes nothing else: on the model's top 20 layers, the build of seis's
# scripts/build_reference.sh, the unchanged sources built by 41_ and the rebuild with NLYR=64 write
# the same archive.
def archive(binary_dir, catalog, short):
    saved = os.environ.get("SEIS_BIN_DIR", "")
    os.environ["SEIS_BIN_DIR"] = str(binary_dir)
    try:
        # the build in binary_dir, not the package's own bin, which the wrapper also searches
        assert program_path("hyp2000").resolve().parent == Path(binary_dir).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            reference_hypo.locate(catalog, inv, short, use_catalog_trial=True, workdir=tmp)
            return (Path(tmp) / "seis.arc").read_bytes()
    finally:
        os.environ["SEIS_BIN_DIR"] = saved


stock = Path(os.environ["SEIS_BIN_DIR"].split(os.pathsep)[0])
builds = dict(build_reference_sh=stock, nlyr20=HYP2000.parent / "nlyr20", nlyr64=HYP2000)
archives = {name: archive(d, events, top20) for name, d in builds.items()}
location["trials_as_hyp2000_started"] = dict(
    note="events whose header trial, as seis reads it, is hyp2000's first iteration as its print file shows it "
         "(0.01 minute, 0.01 km)", **trials_checked)
location["setup"] = dict(model_layers=int(model.sizes["depth"]), nlyr_stock=20, nlyr_rebuild=64,
                         print_precision=dict(model_km_s=0.01, picks_s=0.01, trial_minutes=0.01, trial_time_s=0.01))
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
chain = run_hyp2000(oracle_catalog(chain_picks, chain_events, chain_assignments))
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
                    oracle_events=len(chain_events), oracle_hypoinverse_located=int(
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
picks_identical = json.loads((OUT / "oracle_seisbench.json").read_text())["verdict"] == "identical"
chain_scores["acceptance"] = []
for criterion, row in accepted.items():
    if criterion in mine_v:  # seis's verdicts recomputed here are acceptance.json's
        limit, observed, met = mine_v[criterion]
        assert (limit, met) == (row["limit"], row["verdict"] == "met"), criterion
        limit, observed, met = theirs_v[criterion]
        basis = "scored on the chain's catalog"
    else:  # the pick criteria: the chain's picks are SeisBench's, identical to seis's
        assert picks_identical and criterion in {"SCSN pick recall", "SCSN median |Δt|", "OSF pick recall",
                                                 "OSF median |Δt|"}, criterion
        observed, met, basis = row["observed"], row["verdict"] == "met", "the picks are identical"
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
