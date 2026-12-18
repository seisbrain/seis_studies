# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original GrowClust, ph2dt and hypoDD on the inputs seis relocated.

The script rebuilds the inputs of scripts/01_relocate.py (catalog, stations, model, catalog and
correlation differential times, and seis's ph2dt rows), reruns its two relocations with seis,
checks them against results/catalogs.csv, and runs the original programs on the same inputs
through seis's reference wrappers (seis.test.reference.growclust and .hypodd, the ones seis's own
oracle tests use), which write the programs' input files and read their outputs:

- GrowClust on the same differential times. seis's copy reads its algorithm parameters from a
  namelist when one is given (vendor/README.md); this run gives none, so the compiled defaults
  apply. When GROWCLUST_UPSTREAM_SRC names the unmodified upstream SRC folder (REPRODUCE.md), the
  unmodified program is built (-O3 and -O0) and run as well; when scripts/40_build_growclust_f64.sh
  has built the original with every real in double precision (an experiment), that runs too.
- hypoDD 2.1b (a black box; its source is not read) on seis's ph2dt rows and the same correlation
  times, and end to end: the original ph2dt on the catalog's picks, then hypoDD; and once more
  without the picks that their arrivals weigh 0. When HYPODD_O0_BIN_DIR names an unoptimised
  build, the first two runs are repeated with it.

Writes results/oracle_events.csv (per run and event), oracle_metrics.csv (the page's table from
each run), oracle_ph2dt.csv (seis's ph2dt rows against the original's) and oracle_relocation.json.
"""

from pathlib import Path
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
import seis.locate.hypodd as hdd
from seis.core import to_obspy, velocity
from seis.core._relative import event_numbers
from seis.test.reference import growclust as ref_grow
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


def growclust_run(work, binary=None):
    """The original GrowClust through the wrapper (the compiled defaults); ``binary``: that folder."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        ref_grow.relocate(objects, inv, model, differential_times=growclust_times, min_cc=0.7, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    return growclust_table(work / "out.growclust_cat")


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
        r = grow.relocate_tables(locate.events_table(catalog), inv, rounded, differential_times=growclust_times,
                                 min_cc=0.7, vpvs_factor=1.74)
        runs["GrowClust, seis on the original's rounded model"] = table(dict(
            event_id=r.event_id, relocated=r.relocated, cluster=r.cluster.where(r.relocated),
            latitude=r.latitude, longitude=r.longitude, depth=r.depth))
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
    h, z = np.hypot(d[:, 0], d[:, 1])[both] * 1000, np.abs(d[:, 2])[both] * 1000
    compare.append(dict(run=run, relocated=int(used.sum()), same_relocated=bool((mine.relocated == t.relocated).all()),
                        same_clusters=bool((mine.cluster.fillna(-1) == t.cluster.fillna(-1)).all()),
                        median_horizontal_m=float(np.median(h)), p90_horizontal_m=float(np.percentile(h, 90)),
                        p99_horizontal_m=float(np.percentile(h, 99)), largest_horizontal_m=float(h.max()),
                        median_depth_m=float(np.median(z)), p99_depth_m=float(np.percentile(z, 99)),
                        p90_depth_m=float(np.percentile(z, 90)), largest_depth_m=float(z.max()),
                        largest_horizontal_at=int(ids[both][np.argmax(h)]), largest_depth_at=int(ids[both][np.argmax(z)])))
metrics_table = pd.DataFrame(rows)
# the page's table: each number's difference from seis's (km, correlation, degrees)
table_by_run = metrics_table.set_index("run")
for c in compare:
    a, b = table_by_run.loc[c["run"]], table_by_run.loc[f"{c['run'].split(',')[0]}, seis"]
    c["table_differences"] = {k: float(a[k] - b[k]) for k in ("median_km", "correlation", "depth_iqr_km", "dip", "direction")}
metrics_table.to_csv(OUT / "oracle_metrics.csv", index=False)
report["comparison"] = compare
# The tolerances: seis's GrowClust tests against the single-precision original on its EXAMPLE
# (PORTING.md, "Tolerances"), seis's HypoDD tests' LSQR caps on HypoDD's example 1, and ph2dt's rows
by_run = {c["run"]: c for c in compare}
gc, dd = by_run["GrowClust, original"], by_run["HypoDD, original on seis's ph2dt rows"]
end = by_run["HypoDD, original with its ph2dt"]
report["tolerances"] = [
    dict(criterion=f"GrowClust: {k}", tolerance=t, observed=v, met=ok) for k, t, v, ok in (
        ("same events relocated", "mismatch <= 0.5 %", gc["same_relocated"], gc["same_relocated"]),
        ("median horizontal", "<= 1.5 m", gc["median_horizontal_m"], gc["median_horizontal_m"] <= 1.5),
        ("median depth", "<= 1.5 m", gc["median_depth_m"], gc["median_depth_m"] <= 1.5),
        ("p90 horizontal", "<= 30 m", gc["p90_horizontal_m"], gc["p90_horizontal_m"] <= 30),
        ("p90 depth", "<= 60 m", gc["p90_depth_m"], gc["p90_depth_m"] <= 60),
        ("p99 horizontal", "<= 75 m", gc["p99_horizontal_m"], gc["p99_horizontal_m"] <= 75),
        ("p99 depth", "<= 600 m", gc["p99_depth_m"], gc["p99_depth_m"] <= 600))] + [
    dict(criterion=f"HypoDD on seis's ph2dt rows: {k}", tolerance=t, observed=v, met=v < cap)
    for k, t, v, cap in (("largest horizontal", "< 6.7 m", dd["largest_horizontal_m"], 6.7),
                         ("largest depth", "< 7.8 m", dd["largest_depth_m"], 7.8))] + [
    dict(criterion=f"ph2dt and HypoDD, end to end: {k}", tolerance=t, observed=v, met=v < cap)
    for k, t, v, cap in (("largest horizontal", "< 6.7 m", end["largest_horizontal_m"], 6.7),
                         ("largest depth", "< 7.8 m", end["largest_depth_m"], 7.8))] + [
    dict(criterion=f"ph2dt rows: {k}", tolerance="identical", observed=v, met=v)
    for k, v in (("the same rows", report["ph2dt"]["seis_only"] == report["ph2dt"]["original_only"] == 0),
                 ("the same rows, zero-weight picks removed from the original's input",
                  report["ph2dt_zero_weight_picks_removed"]["seis_only"]
                  == report["ph2dt_zero_weight_picks_removed"]["original_only"] == 0))]
# The verdicts, from the records above (CONTRIBUTING.md, "Oracles")
checks = {t["criterion"]: t["met"] for t in report["tolerances"]}
gc_ok = all(v for k, v in checks.items() if k.startswith("GrowClust"))
f64 = by_run.get("GrowClust, double-precision original")
# the double-precision build reproduces seis when it relocates the same events, within a printed unit
f64_ok = bool(f64 and f64["same_relocated"] and f64["largest_horizontal_m"] <= 1.5 and f64["largest_depth_m"] <= 1.5)
rows_ok = checks["ph2dt rows: the same rows"]
dd_ok = checks["HypoDD on seis's ph2dt rows: largest horizontal"] and checks["HypoDD on seis's ph2dt rows: largest depth"]
zero_ok = checks["ph2dt rows: the same rows, zero-weight picks removed from the original's input"]
report["verdicts"] = {
    "correlation delays": "none: no original program",
    "GrowClust": "agrees within tolerance" if gc_ok else "differs: documented deviation" if f64_ok else "differs: not explained",
    # seis's ph2dt drops zero-weight picks the original uses (its documentation says it uses them)
    "ph2dt and HypoDD": "agrees within tolerance" if rows_ok and dd_ok
    else "differs: seis defect" if dd_ok and zero_ok else "differs: not explained"}
report["builds"] = dict(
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
