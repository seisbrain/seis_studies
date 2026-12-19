# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original GrowClust, ph2dt and hypoDD on the inputs seis relocated.

The script rebuilds the inputs of scripts/01_relocate.py (catalog, stations, model, catalog and
correlation differential times, and seis's ph2dt rows), reruns its two relocations with seis,
checks them against results/catalogs.csv, and runs the original programs on the same inputs
through seis's reference wrappers (seis.test.reference.growclust and .hypodd, the ones seis's own
oracle tests use), which write the programs' input files and read their outputs:

- GrowClust on the same differential times, written in full (the wrapper prints the times to 5
  decimals and the coefficients to 4; that printed input is an experiment here, given to the
  originals and, rounded the same way, to seis). seis's copy reads its algorithm parameters from a
  namelist when one is given (vendor/README.md); this run gives none, so the compiled defaults
  apply. When GROWCLUST_UPSTREAM_SRC names the unmodified upstream SRC folder (REPRODUCE.md), the
  unmodified program is built (-O3 and -O0) and run as well; when scripts/40_build_growclust_f64.sh
  has built the original with every real in double precision (an experiment), that runs too.
- hypoDD 2.1b (a black box; its source is not read) on seis's ph2dt rows and the same correlation
  times, and end to end: the original ph2dt on the catalog's picks, then hypoDD; and once more
  without the picks that their arrivals weigh 0. When HYPODD_O0_BIN_DIR names an unoptimised
  build, the first two runs are repeated with it.

With SEIS_SOURCE, seis is also run on GrowClust's EXAMPLE from that checkout, as seis's test of it
runs, for the percentiles its tolerances are stated over.

Writes results/oracle_events.csv (per run and event), oracle_metrics.csv (the page's table from
each run), oracle_ph2dt.csv (seis's ph2dt rows against the original's) and oracle_relocation.json.
"""

from pathlib import Path
import gzip
import inspect
import json
import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import seis
from seis import locate
import seis.io as sio
import seis.waveform as wf
import seis.locate.growclust as grow
from seis.locate.growclust import io as grow_io
import seis.locate.hypodd as hdd
from seis.core import to_obspy, velocity
from seis.core._relative import event_numbers
from seis.test.reference import growclust as ref_grow
from seis.test.reference.growclust import core as ref_grow_core
from seis.test.reference import hypodd as ref_hdd
from seis.test.reference.growclust.core import read_catalog
from seis.test.reference.hypodd.core import _read_reloc

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("growclust", "ph2dt", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
UPSTREAM = Path(os.environ["GROWCLUST_UPSTREAM_SRC"]) if os.environ.get("GROWCLUST_UPSTREAM_SRC") else None


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- The inputs of scripts/01_relocate.py ------------------------------------------------------
data = STUDY / "data/magna-relocation"
catalog = sio.read_events(data / "events.xml")
inv = seis.read_inventory(data / "stations.xml")
vp = np.array([3400, 5900, 6400, 7500, 7900])
model = velocity.layered_model(np.array([0, 1400, 15500, 25400, 42000]) - 1500, vp, vp / 1.74)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ct = locate.catalog_differential_times(catalog)
    filtered = seis.read(data / "waveforms.mseed").detrend("demean").filter(
        "bandpass", freqmin=1.5, freqmax=15, corners=4, zerophase=True)
    measured = wf.correlation_differential_times(catalog, filtered, pre=0.25, post=1.0, max_lag=0.3)
    del filtered
    cc = measured[measured.cc >= 0.7]
    ph = hdd.ph2dt_differential_times(catalog, inv)
growclust_times = pd.concat([ct.assign(cc=0.0), cc], ignore_index=True)
# The reference wrappers read ObsPy objects: the same catalog, converted
objects = to_obspy(catalog)
numbers = event_numbers(objects)
by_number = {v: k for k, v in numbers.items()}
committed = pd.read_csv(OUT / "catalogs.csv").set_index("event_id")
pang = pd.read_csv(data / "pang2020/magna.txt", sep=r"\s+", skiprows=12).set_index("eid")


def short(eid):
    return int(str(eid).split("/")[-1])


def table(rows):
    """event_id (the short number of results/catalogs.csv), relocated, cluster, lat, lon, depth (m)."""
    return pd.DataFrame(rows).assign(event_id=lambda x: x.event_id.map(short)).set_index("event_id").sort_index()


# --- seis, as scripts/01_relocate.py runs it ----------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    gc = grow.relocate(catalog, inv, model, differential_times=growclust_times, min_cc=0.7, vpvs_factor=1.74)
    dd = hdd.relocate(catalog, inv, model, differential_times=pd.concat([ph, cc], ignore_index=True), solver="lsqr")


def seis_table(result, name):
    o = result.origins.query("preferred")
    return table(dict(event_id=o.event_id, relocated=o.method_id.str.lower().str.endswith(name.lower()),
                      cluster=o.cluster, latitude=o.latitude, longitude=o.longitude, depth=o.depth))


runs = {"GrowClust, seis": seis_table(gc, "GrowClust"), "HypoDD, seis": seis_table(dd, "HypoDD")}
for name in ("GrowClust", "HypoDD"):
    mine = runs[f"{name}, seis"]
    want = committed.loc[mine.index]
    assert (mine.relocated == want[f"{name}_used"]).all(), name
    for c in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(mine[c], want[f"{name}_{c}"], rtol=0, atol=1e-9)


# --- The originals -------------------------------------------------------------------------------
def growclust_table(path):
    out = read_catalog(path)
    out = out[out.evid.between(1, len(numbers))]
    moved = out.n_branch.gt(1)
    return table(dict(event_id=[by_number[i] for i in out.evid], relocated=moved.to_numpy(),
                      cluster=out.cluster.where(moved).to_numpy(), latitude=out.latitude.to_numpy(),
                      longitude=out.longitude.to_numpy(), depth=out.depth.to_numpy() * 1000))


def hypodd_table(work):
    reloc = _read_reloc(work / "hypoDD.reloc").set_index("number")
    start = catalog.origins.query("preferred").set_index("event_id")
    rows = []
    for eid, number in numbers.items():
        moved = number in reloc.index
        r = reloc.loc[number] if moved else start.loc[eid]
        rows.append(dict(event_id=eid, relocated=moved, cluster=r.cluster if moved else np.nan, latitude=r.latitude,
                         longitude=r.longitude, depth=(r.depth - 1.5) * 1000 if moved else r.depth))
    return table(rows)


def build_upstream(folder, opt="-O3"):
    folder.mkdir(parents=True)
    for f in UPSTREAM.glob("*.f90"):
        shutil.copy(f, folder / f.name)
    order = ["grow_params.f90", "input_subs.f90", "vel_subs.f90", "stats_subs.f90", "growclust.f90"]
    subprocess.run(["gfortran", opt, "-mcmodel=medium", *order, "-o", "growclust"], cwd=folder, check=True,
                   capture_output=True, timeout=600)
    return folder


# The wrapper prints the differential times to 5 decimals and the coefficients to 4 in
# xcordata.txt, where seis uses them in full. The oracle runs get them in full (%.17g): the
# wrapper's own writer with those two formats changed, in memory.
WRAPPER_WRITE = ref_grow_core.write_inputs
_source = inspect.getsource(WRAPPER_WRITE)
assert _source.count("{row.dt:.5f}") == 1 and _source.count("{row.rxcor:.4f}") == 1, "the wrapper's formats"
_namespace = dict(ref_grow_core.__dict__)
exec(compile(_source.replace("{row.dt:.5f}", "{row.dt:.17g}").replace("{row.rxcor:.4f}", "{row.rxcor:.17g}"),
             "write_inputs_full_precision", "exec"), _namespace)
FULL_WRITE = _namespace["write_inputs"]


def growclust_run(work, binary=None, full=True):
    """The original GrowClust through the wrapper (the compiled defaults); ``binary``: that folder;
    ``full``: the differential times and coefficients in full, else as the wrapper prints them."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    ref_grow_core.write_inputs = FULL_WRITE if full else WRAPPER_WRITE
    try:
        ref_grow.relocate(objects, inv, model, differential_times=growclust_times, min_cc=0.7, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
        ref_grow_core.write_inputs = WRAPPER_WRITE
    return growclust_table(work / "out.growclust_cat")


def seis_growclust(times, velocity_model=model):
    r = grow.relocate_tables(locate.events_table(catalog), inv, velocity_model, differential_times=times,
                             min_cc=0.7, vpvs_factor=1.74)
    return table(dict(event_id=r.event_id, relocated=r.relocated, cluster=r.cluster.where(r.relocated),
                      latitude=r.latitude, longitude=r.longitude, depth=r.depth)), r


def hypodd_run(work, cat=None, binary=None, **kw):
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        ref_hdd.relocate(objects if cat is None else cat, inv, model, cross_dt=cc, solver="lsqr", workdir=work, **kw)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    return hypodd_table(work)


def read_dt_ct(path):
    rows, pair = [], None
    for line in path.read_text().splitlines():
        f = line.split()
        if f[0] == "#":
            pair = (by_number[int(f[1])], by_number[int(f[2])])
        else:
            rows.append(dict(event_id_1=pair[0], event_id_2=pair[1], station=f[0], phase=f[4],
                             travel_time_1=float(f[1]), travel_time_2=float(f[2]), weight=float(f[3])))
    return pd.DataFrame(rows)


def compare_ph2dt(theirs):
    mine = ph[["event_id_1", "event_id_2", "station", "phase", "travel_time_1", "travel_time_2", "weight"]]
    m = mine.merge(theirs, on=["event_id_1", "event_id_2", "station", "phase"], how="outer", suffixes=("", "_o"),
                   indicator=True)
    both = m[m._merge == "both"]
    return m, dict(seis_rows=len(mine), original_rows=len(theirs), common=len(both),
                   seis_only=int((m._merge == "left_only").sum()), original_only=int((m._merge == "right_only").sum()),
                   largest_time_difference_s=float(np.abs(both[["travel_time_1", "travel_time_2"]].to_numpy()
                                                          - both[["travel_time_1_o", "travel_time_2_o"]].to_numpy()).max()),
                   largest_weight_difference=float(np.abs(both.weight - both.weight_o).max()))


# Picks whose arrival weighs them 0: seis's ph2dt never uses them (crates/seis-hypodd, MIN_PICK_WEIGHT)
zero = objects.copy()
zero_picks = []
for e in zero:
    o = e.preferred_origin() or e.origins[-1]
    ids = {str(a.pick_id) for a in o.arrivals if a.time_weight == 0}
    zero_picks += [dict(event_id=str(e.resource_id), pick_id=str(p.resource_id), station=p.waveform_id.station_code)
                   for p in e.picks if str(p.resource_id) in ids]
    e.picks = [p for p in e.picks if str(p.resource_id) not in ids]
    o.arrivals = [a for a in o.arrivals if str(a.pick_id) not in ids]

F64 = STUDY / "build/growclust_f64/growclust_f64"
O0 = Path(os.environ["HYPODD_O0_BIN_DIR"]) if os.environ.get("HYPODD_O0_BIN_DIR") else None
report = {"zero_weight_picks": zero_picks}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs["GrowClust, original"] = growclust_run(tmp / "gc")
        # Deviation 2 of seis's GrowClust: the original traces rays in its fine model rounded in
        # vzfine.txt; seis on that rounded model (depths from the original's datum, the mean
        # elevation of its station list), and the travel-time grids of both
        datum = float(pd.read_csv(tmp / "gc" / "stlist.txt", sep=r"\s+", header=None)[3].mean())
        rounded = sio.read_velocity_model(tmp / "gc" / "vzfine.txt", format="growclust.vzmodel", datum=datum,
                                          vpvs_factor=1.74)
        runs["GrowClust, seis on the original's rounded model"], r = seis_growclust(growclust_times, rounded)
        lines = (tmp / "gc" / "growclust.inp").read_text().splitlines()
        grid = [line for line in lines if len(line.split()) == 3 and line.split()[0] == "0.0"][:2]
        report["travel_time_grid"] = dict(original_km=grid, seis_m=r.attrs["travel_time_grid"])
        if UPSTREAM is not None:
            for opt in ("-O3", "-O0"):
                growclust_run(tmp / f"gc-up{opt}", build_upstream(tmp / f"upstream{opt}", opt))
                report[f"upstream_growclust_identical{'' if opt == '-O3' else '_O0'}"] = (
                    (tmp / "gc" / "out.growclust_cat").read_bytes() == (tmp / f"gc-up{opt}" / "out.growclust_cat").read_bytes())
        if F64.is_file():
            (tmp / "f64").mkdir()
            (tmp / "f64" / "growclust").symlink_to(F64)
            runs["GrowClust, double-precision original"] = growclust_run(tmp / "gc-f64", tmp / "f64")
            runs["GrowClust, double-precision original, inputs as the wrapper prints them"] = growclust_run(
                tmp / "gc-f64-printed", tmp / "f64", full=False)
        # The experiment on the wrapper's printed inputs: the original given them, and seis given
        # the times and coefficients rounded as the wrapper prints them
        runs["GrowClust, original, inputs as the wrapper prints them"] = growclust_run(tmp / "gc-printed", full=False)
        runs["GrowClust, seis, inputs rounded as the wrapper prints them"] = seis_growclust(
            growclust_times.assign(dt=growclust_times.dt.round(5), cc=growclust_times.cc.round(4)))[0]
        runs["HypoDD, original on seis's ph2dt rows"] = hypodd_run(tmp / "dd", catalog_dt=ph)
        runs["HypoDD, original with its ph2dt"] = hypodd_run(tmp / "dd-ph2dt")
        runs["HypoDD, original with its ph2dt, zero-weight picks removed"] = hypodd_run(tmp / "dd-zero", cat=zero)
        if O0 is not None:
            for name in ("dd", "dd-ph2dt"):
                hypodd_run(tmp / f"{name}-O0", binary=O0, **({"catalog_dt": ph} if name == "dd" else {}))
                report[f"hypodd_O0_identical, {name}"] = (
                    (tmp / name / "hypoDD.reloc").read_bytes() == (tmp / f"{name}-O0" / "hypoDD.reloc").read_bytes())
    # ph2dt: seis's rows against the original's dt.ct, by event pair, station and phase
    m, report["ph2dt"] = compare_ph2dt(read_dt_ct(tmp / "dd-ph2dt" / "dt.ct"))
    m.to_csv(OUT / "oracle_ph2dt.csv", index=False)
    report["ph2dt_zero_weight_picks_removed"] = compare_ph2dt(read_dt_ct(tmp / "dd-zero" / "dt.ct"))[1]

events = pd.concat({k: v for k, v in runs.items()}, names=["run", "event_id"]).reset_index()
events.to_csv(OUT / "oracle_events.csv", index=False)


# --- The page's table from each run (scripts/01_relocate.py's metrics) --------------------------
def position(lon, lat, depth):
    return np.column_stack([(lon + 112.08) * 111.19 * np.cos(np.radians(40.75)), (lat - 40.75) * 111.19, depth])


def metrics(x, reference):
    dx = x - x.mean(axis=0)
    dy = reference - reference.mean(axis=0)
    slope = np.linalg.lstsq(dx[:, :2], dx[:, 2], rcond=None)[0]
    return dict(n=len(x), median_km=np.median(np.linalg.norm(dx - dy, axis=1)),
                correlation=np.corrcoef(pdist(x), pdist(reference))[0, 1],
                depth_iqr_km=np.ptp(np.percentile(x[:, 2], [25, 75])),
                dip=np.degrees(np.arctan(np.linalg.norm(slope))), direction=np.degrees(np.arctan2(*slope)) % 360)


ids = committed.index
truth = position(pang.loc[ids].lon, pang.loc[ids].lat, pang.loc[ids].dep)
rows, compare = [], []
for run, t in runs.items():
    t = t.loc[ids]
    used = t.relocated.to_numpy()
    x = position(t.longitude, t.latitude, t.depth / 1000)
    rows.append(dict(run=run, **metrics(x[used], truth[used])))
    seis_run = f"{run.split(',')[0]}, seis"
    mine = runs[seis_run].loc[ids]
    both = (mine.relocated & t.relocated).to_numpy()
    d = position(t.longitude, t.latitude, t.depth / 1000) - position(mine.longitude, mine.latitude, mine.depth / 1000)
    h_all, z_all = np.hypot(d[:, 0], d[:, 1]) * 1000, np.abs(d[:, 2]) * 1000
    h, z = h_all[both], z_all[both]
    compare.append(dict(run=run, relocated=int(used.sum()), same_relocated=bool((mine.relocated == t.relocated).all()),
                        all_events=len(ids), **{f"all_events_{q}_{c}_m": float(np.percentile(v, int(q[1:])))
                                                for c, v in (("horizontal", h_all), ("depth", z_all))
                                                for q in ("p50", "p90", "p99")},
                        same_clusters=bool((mine.cluster.fillna(-1) == t.cluster.fillna(-1)).all()),
                        median_horizontal_m=float(np.median(h)), p90_horizontal_m=float(np.percentile(h, 90)),
                        p99_horizontal_m=float(np.percentile(h, 99)), largest_horizontal_m=float(h.max()),
                        median_depth_m=float(np.median(z)), p99_depth_m=float(np.percentile(z, 99)),
                        p90_depth_m=float(np.percentile(z, 90)), largest_depth_m=float(z.max()),
                        largest_horizontal_at=int(ids[both][np.argmax(h)]), largest_depth_at=int(ids[both][np.argmax(z)])))
metrics_table = pd.DataFrame(rows)


def pairwise(name, base):
    """Run ``name`` against run ``base``, over the events both relocate (m)."""
    a, b = runs[name].loc[ids], runs[base].loc[ids]
    both = (a.relocated & b.relocated).to_numpy()
    d = position(a.longitude, a.latitude, a.depth / 1000) - position(b.longitude, b.latitude, b.depth / 1000)
    h, z = np.hypot(d[:, 0], d[:, 1])[both] * 1000, np.abs(d[:, 2])[both] * 1000
    return dict(run=name, against=base, relocated=int(a.relocated.sum()), against_relocated=int(b.relocated.sum()),
                same_relocated=bool((a.relocated == b.relocated).all()),
                only_in_run=[int(i) for i in ids[(a.relocated & ~b.relocated).to_numpy()]],
                median_horizontal_m=float(np.median(h)), median_depth_m=float(np.median(z)),
                p99_horizontal_m=float(np.percentile(h, 99)), p99_depth_m=float(np.percentile(z, 99)),
                largest_horizontal_m=float(h.max()), largest_depth_m=float(z.max()))


# What the wrapper's printed inputs do, and what the double-precision build shows
report["growclust_inputs"] = [pairwise(a, b) for a, b in (
    ("GrowClust, original", "GrowClust, seis"),
    ("GrowClust, double-precision original", "GrowClust, seis"),
    ("GrowClust, original, inputs as the wrapper prints them", "GrowClust, seis"),
    ("GrowClust, double-precision original, inputs as the wrapper prints them", "GrowClust, seis"),
    ("GrowClust, seis, inputs rounded as the wrapper prints them",
     "GrowClust, double-precision original, inputs as the wrapper prints them"),
    ("GrowClust, original, inputs as the wrapper prints them", "GrowClust, original"))
    if a in runs and b in runs]

# The tolerance's EXAMPLE: seis against the published single-precision output of GrowClust's
# EXAMPLE, as seis's test of it runs (when SEIS_SOURCE names the seis checkout): the percentiles
# over all its events, as the tolerances are stated, and over those it relocates
if os.environ.get("SEIS_SOURCE"):
    ex = Path(os.environ["SEIS_SOURCE"]) / "vendor/growclust/EXAMPLE"
    with tempfile.TemporaryDirectory() as tmp:
        xcor = Path(tmp) / "xcordata.txt"
        xcor.write_bytes(gzip.decompress((ex / "IN/xcordata.txt.gz").read_bytes()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = grow.relocate_tables(
                grow_io.read_evlist_inputs(ex / "IN/evlist.txt", fmt=1), grow_io.read_stlist_inputs(ex / "IN/stlist.txt", fmt=1),
                sio.read_velocity_model(ex / "IN/vzmodel.txt", format="growclust.vzmodel", vpvs_factor=1.732),
                differential_times=grow_io.read_xcordat_inputs(xcor, tdif_fmt=12), vpvs_factor=1.732,
                min_ray_parameter=0.0, tt_dep0=0.0, tt_dep1=26000.0, tt_ddep=1000.0, tt_del0=0.0, tt_del1=200000.0,
                tt_ddel=2000.0, min_cc=0.6, max_station_distance=80000.0, max_rms=0.2, min_pair_cc=0.0,
                min_cc_keep=0.0, min_good=0, p_only=False, n_bootstrap=0)
    o = grow_io.read_catalog(ex / "OUT/out.growclust_cat")
    dh = 111195.0 * np.hypot(t.latitude - o.latitude, (t.longitude - o.longitude) * np.cos(np.radians(39.67)))
    dz = (t.depth - o.depth).abs()
    moved = o.relocated.to_numpy(bool)
    report["growclust_example"] = {
        name: dict(events=int(sel.sum()), **{f"{q}_{c}_m": float(np.percentile(np.asarray(v)[sel], int(q[1:])))
                                             for c, v in (("horizontal", dh), ("depth", dz)) for q in ("p50", "p90", "p99")})
        for name, sel in (("all events", np.ones(len(o), bool)), ("relocated events", moved))}
# the page's table: each number's difference from seis's (km, correlation, degrees)
table_by_run = metrics_table.set_index("run")
for c in compare:
    a, b = table_by_run.loc[c["run"]], table_by_run.loc[f"{c['run'].split(',')[0]}, seis"]
    c["table_differences"] = {k: float(a[k] - b[k]) for k in ("median_km", "correlation", "depth_iqr_km", "dip", "direction")}
metrics_table.to_csv(OUT / "oracle_metrics.csv", index=False)
report["comparison"] = compare
# The tolerances: seis's GrowClust tests against the single-precision original on its EXAMPLE
# (PORTING.md, "Tolerances", percentiles over all events, relocated or not), seis's HypoDD tests'
# LSQR caps on HypoDD's example 1, and ph2dt's rows
by_run = {c["run"]: c for c in compare}
gc, dd = by_run["GrowClust, original"], by_run["HypoDD, original on seis's ph2dt rows"]
end = by_run["HypoDD, original with its ph2dt"]
zero_end = by_run["HypoDD, original with its ph2dt, zero-weight picks removed"]


def same_rows(c):
    """ph2dt's rows the same, by key and value (dt.ct prints travel times to the millisecond)."""
    return bool(c["seis_only"] == c["original_only"] == 0 and c["largest_time_difference_s"] <= 0.0005
                and c["largest_weight_difference"] <= 1e-9)


report["tolerances"] = [
    dict(criterion=f"GrowClust: {k}", tolerance=t, observed=v, met=ok) for k, t, v, ok in (
        ("same events relocated", "mismatch <= 0.5 %", gc["same_relocated"], gc["same_relocated"]),
        *((f"{q} {c}, all events", f"<= {cap} m", gc[f"all_events_{q}_{c}_m"], gc[f"all_events_{q}_{c}_m"] <= cap)
          for q, c, cap in (("p50", "horizontal", 1.5), ("p50", "depth", 1.5), ("p90", "horizontal", 30),
                            ("p90", "depth", 60), ("p99", "horizontal", 75), ("p99", "depth", 600))))] + [
    dict(criterion=f"HypoDD on seis's ph2dt rows: {k}", tolerance=t, observed=v, met=v < cap)
    for k, t, v, cap in (("largest horizontal", "< 6.7 m", dd["largest_horizontal_m"], 6.7),
                         ("largest depth", "< 7.8 m", dd["largest_depth_m"], 7.8))] + [
    dict(criterion=f"ph2dt and HypoDD, end to end: {k}", tolerance=t, observed=v, met=v < cap)
    for k, t, v, cap in (("largest horizontal", "< 6.7 m", end["largest_horizontal_m"], 6.7),
                         ("largest depth", "< 7.8 m", end["largest_depth_m"], 7.8))] + [
    dict(criterion=f"ph2dt rows: {k}", tolerance="identical (times to the printed millisecond, weights to 1e-9)",
         observed=v, met=v)
    for k, v in (("the same rows", same_rows(report["ph2dt"])),
                 ("the same rows, zero-weight picks removed from the original's input",
                  same_rows(report["ph2dt_zero_weight_picks_removed"])))] + [
    dict(criterion=f"ph2dt and HypoDD, zero-weight picks removed from the original's input: {k}", tolerance=t,
         observed=v, met=v < cap)
    for k, t, v, cap in (("largest horizontal", "< 6.7 m", zero_end["largest_horizontal_m"], 6.7),
                         ("largest depth", "< 7.8 m", zero_end["largest_depth_m"], 7.8))]
# The verdicts, from the records above (CONTRIBUTING.md, "Oracles")
checks = {t["criterion"]: t["met"] for t in report["tolerances"]}
gc_ok = all(v for k, v in checks.items() if k.startswith("GrowClust"))
f64 = by_run.get("GrowClust, double-precision original")
# the double-precision build reproduces seis when it relocates the same events, within a printed unit
f64_ok = bool(f64 and f64["same_relocated"] and f64["same_clusters"] and f64["largest_horizontal_m"] <= 1.5 and f64["largest_depth_m"] <= 1.5)

def passed(prefix):
    return all(v for k, v in checks.items() if k.startswith(prefix))


rows_ok = checks["ph2dt rows: the same rows"]
dd_ok = passed("HypoDD on seis's ph2dt rows")
end_ok = passed("ph2dt and HypoDD, end to end")
# the defect's evidence: without the zero-weight picks the original writes seis's rows, and the
# end-to-end relocation is within the tolerance
zero_ok = (checks["ph2dt rows: the same rows, zero-weight picks removed from the original's input"]
           and passed("ph2dt and HypoDD, zero-weight picks removed"))
report["verdicts"] = {
    "correlation delays": "none: no original program",
    "GrowClust": "agrees within tolerance" if gc_ok else "differs: documented deviation" if f64_ok else "differs: not explained",
    # seis's ph2dt drops zero-weight picks the original uses (its documentation says it uses them)
    "ph2dt and HypoDD": "agrees within tolerance" if rows_ok and dd_ok and end_ok
    else "differs: seis defect" if dd_ok and zero_ok else "differs: not explained"}
report["builds"] = dict(
    xcordata="GrowClust's xcordata.txt: dt and rxcor with %.17g (an in-memory copy of the wrapper's "
             "write_inputs); the runs 'inputs as the wrapper prints them': %.5f and %.4f, bbe14a0's",
    growclust="SEIS_BIN_DIR/growclust: seis's reference build of its vendored GrowClust (CMake Release, -O3)",
    upstream="GROWCLUST_UPSTREAM_SRC compiled with gfortran -O3 -mcmodel=medium, and -O0" if UPSTREAM else None,
    double_precision=(STUDY / "build/growclust_f64/flags.txt").read_text().strip() if F64.is_file() else None,
    hypodd="SEIS_BIN_DIR/ph2dt and hypoDD: HypoDD 2.1b, seis's reference build (CMake Release, -O3)",
    hypodd_O0="HYPODD_O0_BIN_DIR/hypoDD, the same source built with -O0" if O0 else None)
save("oracle_relocation", report)
pd.set_option("display.width", 250)
print(metrics_table.to_string())
print(pd.DataFrame(compare).to_string())
print(json.dumps({k: v for k, v in report.items() if k not in ("comparison", "zero_weight_picks")}, indent=1))
