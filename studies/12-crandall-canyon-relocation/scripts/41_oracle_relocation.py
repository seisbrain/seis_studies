# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original GrowClust and HypoDD on the differential times seis relocated.

The script rebuilds the inputs of scripts/01_pairs.py (the same picks, catalog and correlation
differential times, stations and model), reruns every GrowClust and HypoDD call of that script
with seis, checks the results against those it saved, and runs the original programs on the same
inputs through seis's reference wrappers (seis.test.reference.growclust and .hypodd, the ones
seis's own oracle tests use), which write the programs' input files and read their outputs:

- GrowClust: seis vendors it with one modification, the algorithm parameters read from a namelist
  instead of compiled in (vendor/README.md). Every run here sets some of them, so when
  GROWCLUST_UPSTREAM_SRC names the unmodified upstream SRC folder (REPRODUCE.md), each parameter
  set is also compiled into the unmodified program (-O3 and -O0), which is run on the same files.
  When scripts/40_build_growclust_f64.sh has built the original with every real in double
  precision (an experiment, not the oracle), that build runs too.
- HypoDD 2.1b: the binaries are black boxes (its source is not read). When HYPODD_O0_BIN_DIR names
  an unoptimised build, every run is repeated with it; when HYPODD_F64_BIN_DIR names a build with
  every real in double precision (compiler flags only, an experiment), so is every run. Each HypoDD
  run is also repeated with seis on the files the wrapper wrote (hdd.io.read_inputs).

The original GrowClust gets the differential times and coefficients in full (the wrapper prints
them to 5 and 4 decimals). More experiments locate the differences: for GrowClust's two
collapse-kept runs with the delays, seis on the original's fine model and the originals given the
times as the wrapper prints them; the
smallest vshiftmax at which GrowClust's merges happen, per program; both HypoDD programs with every
starting depth moved by a few metres; both restarted from either program's positions after the
first iteration set; and both without the events the original's log reports as air quakes in the
first iteration.

Writes results/oracle_events.csv (per test, mode, run and event), oracle_tests.csv (the
collapse's snapshot per test, as results/controls.csv), oracle_comparison.csv, oracle_geometry.csv
and oracle_changes.csv (the tables of the page), oracle_thresholds.csv, oracle_depth_shifts.csv,
oracle_restarts.csv, oracle_without_airquakes.csv, oracle_growclust_inputs.csv and
oracle_relocation.json.
"""

from pathlib import Path
from itertools import combinations
import inspect
import re
import json
import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import obsplus
from obspy.geodetics import gps2dist_azimuth
from seis import locate
from seis.core import velocity
from seis.core._relative import event_numbers
import seis.io as sio
import seis.waveform as wf
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
from seis.test.reference import growclust as ref_grow
from seis.test.reference.growclust import core as ref_grow_core
from seis.test.reference import hypodd as ref_hdd
from seis.test.reference.growclust.core import read_catalog
from seis.test.reference.hypodd.core import _read_reloc

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("growclust", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
UPSTREAM = Path(os.environ["GROWCLUST_UPSTREAM_SRC"]) if os.environ.get("GROWCLUST_UPSTREAM_SRC") else None
os.environ.setdefault("OPSDATA_PATH", str(STUDY / "data" / "obsplus"))
COLLAPSE = "smi:local/248839"


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


def distance(a, b, c, d):
    return gps2dist_azimuth(a, b, c, d)[0] / 1000


# --- The inputs of scripts/01_pairs.py ---------------------------------------------------------
ds = obsplus.load_dataset("crandall_test")
inv = ds.station_client
cat = ds.event_client.get_events()
cat.events.sort(key=lambda e: e.preferred_origin().time)
selected = {}
for e in cat:
    first = {}
    for p in sorted(e.picks, key=lambda p: p.time):
        w = p.waveform_id
        n, s = w.network_code, w.station_code
        active = bool(inv.select(network=n, station=s, time=p.time).get_contents()["stations"])
        key = (n, s, p.phase_hint[0])
        if (p.evaluation_status != "rejected" and p.phase_hint in {"P", "Pb", "Pg", "Pn", "S", "Sb", "Sg", "Sn"}
                and active and key not in first):
            first[key] = p
    selected[str(e.resource_id)] = first
tops = np.array([0, 100, 360, 2040, 2480, 3880, 4140, 30700, 45000])
vp = np.array([3500, 4000, 4300, 4400, 4840, 5810, 6200, 6800, 7900])
vs = np.array([1780, 2040, 2190, 2530, 2780, 3340, 3560, 3910, 4540])
model = velocity.layered_model(tops - 3100, vp, vs)
for event in cat:
    event.picks = list(selected[str(event.resource_id)].values())
    ids = {p.resource_id for p in event.picks}
    for o in event.origins:
        o.arrivals = [a for a in o.arrivals if a.pick_id in ids]
filtered = wf.from_obspy(ds.waveform_client.get_waveforms()).filter(
    "bandpass", freqmin=2, freqmax=12, corners=4, zerophase=True)
selection = dict(max_separation=100000, min_links=1)
settings = dict(**selection, pre=.25, post=1., max_lag=.30, combine="mean", channels={"P": "Z", "S": "NE"})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ct = locate.catalog_differential_times(cat, **selection)
    cc = wf.correlation_differential_times(cat, filtered, **settings)
good = cc[cc.cc >= .6]
inputs = {"catalog": ct, "combined": pd.concat([ct, good], ignore_index=True)}
ev = locate.events_table(cat)
grow_options = dict(max_station_distance=200000, max_rms=.3, rmedmax=.2, distmax=15000, distmax2=12000)
schedule = [(4, 1, .5, -9, -9000, 1, .5, -9, -9000, 70), (4, 1, .5, 6, -9000, 1, .5, 6, -9000, 70)]
dd_options = dict(max_distance=200000, min_obs_ct=4, min_obs_cc=0, iterations=schedule, solver="svd")
numbers = event_numbers(cat)
by_number = {v: k for k, v in numbers.items()}

# The tests of scripts/01_pairs.py, in its order, and more: (program, test, options)
TESTS = {}
for mode in inputs:
    TESTS[mode] = [("GrowClust", "primary", dict(vshiftmax=2000)), ("HypoDD", "primary", dict(remove_airquakes=True)),
                   ("GrowClust", "collapse kept", dict(vshiftmax=5000)),
                   ("HypoDD", "collapse kept", dict(remove_airquakes=False)),
                   ("HypoDD", "LSQR", dict(solver="lsqr"))]
    TESTS[mode] += [("GrowClust", f"vshiftmax={v}", dict(vshiftmax=v))
                    for v in ([4266, 4267, 4997, 4998] if mode == "catalog" else [3071, 3072])]
    TESTS[mode] += [("GrowClust", f"{k}={v}", {k: v}) for k, v in [("max_rms", 1.), ("rmedmax", 1.), ("hshiftmax", 10000)]]
    TESTS[mode] += [("HypoDD", "no residual cutoff", dict(iterations=[(8, *schedule[0][1:])]))]
    for n in range(1, 9):
        prefix = [(min(n, 4), *schedule[0][1:])] + ([(n - 4, *schedule[1][1:])] if n > 4 else [])
        TESTS[mode] += [("HypoDD", f"schedule through {n}", dict(iterations=prefix))]
    # Not in scripts/01_pairs.py: the collapse-kept runs cut after each iteration
    for n in range(1, 9):
        prefix = [(min(n, 4), *schedule[0][1:])] + ([(n - 4, *schedule[1][1:])] if n > 4 else [])
        TESTS[mode] += [("HypoDD", f"collapse kept, through {n}", dict(remove_airquakes=False, iterations=prefix))]


# --- The runs ------------------------------------------------------------------------------------
def seis_run(program, times, opts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if program == "GrowClust":
            r = grow.relocate_tables(ev, inv, model, differential_times=times, **(grow_options | opts))
        else:
            r = hdd.relocate_tables(cat, inv, model, differential_times=times, **(dd_options | opts))
    return r[["event_id", "relocated", "cluster", "latitude", "longitude", "depth"]].assign(
        cluster=lambda x: x.cluster.where(x.relocated))


# The wrapper prints the differential times to 5 decimals and the coefficients to 4 in
# xcordata.txt, where seis uses them in full. The oracle runs get them in full (%.17g): the
# wrapper's own writer with those two formats changed, in memory. The printed input is an
# experiment (oracle_growclust_inputs.csv).
WRAPPER_WRITE = ref_grow_core.write_inputs
_source = inspect.getsource(WRAPPER_WRITE)
assert _source.count("{row.dt:.5f}") == 1 and _source.count("{row.rxcor:.4f}") == 1, "the wrapper's formats"
_namespace = dict(ref_grow_core.__dict__)
exec(compile(_source.replace("{row.dt:.5f}", "{row.dt:.17g}").replace("{row.rxcor:.4f}", "{row.rxcor:.17g}"),
             "write_inputs_full_precision", "exec"), _namespace)
FULL_WRITE = _namespace["write_inputs"]


def growclust_original(times, opts, work, binary=None, full=True):
    """The original GrowClust through seis's wrapper; with ``binary``, that program instead;
    ``full``: the differential times and coefficients in full, else as the wrapper prints them."""
    o = grow_options | opts
    if binary is not None:
        os.environ["SEIS_BIN_DIR"] = str(binary)
    ref_grow_core.write_inputs = FULL_WRITE if full else WRAPPER_WRITE
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_grow.relocate(cat, inv, model, differential_times=times, workdir=work, **o)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
        ref_grow_core.write_inputs = WRAPPER_WRITE
    out = read_catalog(work / "out.growclust_cat")
    out = out[out.evid.between(1, len(cat))]
    return pd.DataFrame(dict(event_id=[by_number[i] for i in out.evid], relocated=out.n_branch.gt(1).to_numpy(),
                             cluster=out.cluster.where(out.n_branch.gt(1)).to_numpy(),
                             latitude=out.latitude.to_numpy(), longitude=out.longitude.to_numpy(),
                             depth=out.depth.to_numpy() * 1000))


def hypodd_original(times, opts, work):
    o = dd_options | opts
    kinds = times.kind if "kind" in times else pd.Series("ct", index=times.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_hdd.relocate(cat, inv, model, catalog_dt=times[kinds.eq("ct")],
                         cross_dt=times[kinds.eq("cc")] if kinds.eq("cc").any() else None, workdir=work, **o)
    reloc = _read_reloc(work / "hypoDD.reloc") if (work / "hypoDD.reloc").exists() else pd.DataFrame()
    if reloc.empty:  # nothing relocated
        reloc = pd.DataFrame(columns=["number", "latitude", "longitude", "depth", "cluster"])
    reloc = reloc.set_index("number")
    rows = []
    for eid, number in numbers.items():
        moved = number in reloc.index
        r = reloc.loc[number] if moved else None
        rows.append(dict(event_id=eid, relocated=moved, cluster=r.cluster if moved else np.nan,
                         latitude=r.latitude if moved else np.nan, longitude=r.longitude if moved else np.nan,
                         depth=r.depth * 1000 - 3100 if moved else np.nan))
    return pd.DataFrame(rows)


def seis_on_files(work):
    """seis on the files the wrapper wrote for hypoDD (times and weights as printed there):
    hdd.io.read_inputs keeps their frame, whose surface is the 3.1 km datum."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = hdd.relocate_tables(**hdd.io.read_inputs(work / "hypoDD.inp"))
    r = r.assign(event_id=r.event_id.astype(int).map(by_number), depth=r.depth - 3100)
    return r[["event_id", "relocated", "cluster", "latitude", "longitude", "depth"]].assign(
        cluster=lambda x: x.cluster.where(x.relocated))


def snapshot(result, program):
    """The collapse's row of results/controls.csv; an event left out has the size the program
    gives it there (GrowClust: a cluster of 1, HypoDD: 0)."""
    r = result.set_index("event_id")
    row = r.loc[COLLAPSE]
    size = int((r.cluster == row.cluster).sum()) if row.relocated else int(program == "GrowClust")
    return dict(relocated=bool(row.relocated), size=size, moved=int(r.relocated.sum()),
                depth_m=float(row.depth) if row.relocated else None)


def build_upstream(params, folder, opt="-O3"):
    """The unmodified upstream GrowClust with ``params`` (km) compiled into grow_params.f90."""
    folder.mkdir(parents=True)
    for f in UPSTREAM.glob("*.f90"):
        shutil.copy(f, folder / f.name)
    text = (folder / "grow_params.f90").read_text()
    for name, value in params.items():
        old = next(line for line in text.splitlines() if f":: {name} =" in line)
        text = text.replace(old, old.split("=")[0] + f"= {value}")
    (folder / "grow_params.f90").write_text(text)
    order = ["grow_params.f90", "input_subs.f90", "vel_subs.f90", "stats_subs.f90", "growclust.f90"]
    subprocess.run(["gfortran", opt, "-mcmodel=medium", *order, "-o", "growclust"], cwd=folder, check=True,
                   capture_output=True, timeout=600)
    return folder


def partition(t):
    t = t.set_index("event_id") if "event_id" in t else t
    return sorted(sorted(x.index) for _, x in t[t.relocated].groupby("cluster"))


def compare(a, b):
    """b against a, both indexed by event_id: relocated sets, clusters, position differences (m)."""
    b = b.reindex(a.index)
    both = a.relocated & b.relocated
    h = np.array([gps2dist_azimuth(a.latitude[i], a.longitude[i], b.latitude[i], b.longitude[i])[0]
                  for i in a.index[both]])
    z = (a.depth - b.depth)[both].abs().to_numpy()
    stats = {}
    for name, x in (("horizontal", h), ("depth", z)):
        stats |= {f"largest_{name}_m": float(x.max()) if len(x) else None,
                  f"median_{name}_m": float(np.median(x)) if len(x) else None,
                  f"p90_{name}_m": float(np.percentile(x, 90)) if len(x) else None,
                  f"p99_{name}_m": float(np.percentile(x, 99)) if len(x) else None}
    sizes = lambda t: sorted(t[t.relocated].groupby("cluster").size())  # noqa: E731
    return dict(base_relocated=int(a.relocated.sum()), other_relocated=int(b.relocated.sum()),
                same_relocated=bool((a.relocated == b.relocated).all()), same_clusters=partition(a) == partition(b),
                same_cluster_sizes=sizes(a) == sizes(b), **stats)


F64 = STUDY / "build/growclust_f64/growclust_f64"
O0 = Path(os.environ["HYPODD_O0_BIN_DIR"]) if os.environ.get("HYPODD_O0_BIN_DIR") else None
# Optional: hypoDD built with every real in double precision (-fdefault-real-8 -fdefault-double-8,
# compiler flags only; REPRODUCE.md), an experiment
HDD_F64 = Path(os.environ["HYPODD_F64_BIN_DIR"]) if os.environ.get("HYPODD_F64_BIN_DIR") else None
WARNINGS = {}
SAVED = {("GrowClust", "primary"): "GrowClust", ("HypoDD", "primary"): "HypoDD", ("HypoDD", "LSQR"): "HypoDD_LSQR",
         ("GrowClust", "collapse kept"): "GrowClust_kept", ("HypoDD", "collapse kept"): "HypoDD_kept"}


def check_saved(mine, program, mode, test):
    """seis as the study ran it: the table scripts/01_pairs.py saved, event by event."""
    saved = pd.read_csv(OUT / f"{SAVED[program, test]}_{mode}.csv").set_index("event_id")
    m = mine.set_index("event_id").loc[saved.index]
    assert (m.relocated == saved.relocated).all(), (program, mode, test)
    assert (m.cluster.fillna(-1) == saved.cluster.where(saved.relocated).fillna(-1)).all(), (program, mode, test)
    for c in ("latitude", "longitude", "depth"):
        assert np.allclose(m[c].to_numpy(float), saved[c].to_numpy(float), rtol=0, atol=1e-9), (program, mode, test, c)
controls = pd.read_csv(OUT / "controls.csv")
events, tests, report = [], [], {"upstream_growclust": {}, "upstream_growclust_O0": {}, "hypodd_O0": {}}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    builds = {}
    f64_bin = None
    if F64.is_file():  # the wrapper runs SEIS_BIN_DIR/growclust
        f64_bin = tmp / "f64"
        f64_bin.mkdir()
        (f64_bin / "growclust").symlink_to(F64)
    for mode, times in inputs.items():
        for k, (program, test, opts) in enumerate(TESTS[mode]):
            mine = seis_run(program, times, opts)
            snap = snapshot(mine, program)
            want = controls[(controls.program == program) & (controls["mode"] == mode) & (controls.test == test)]
            assert len(want) == (0 if test.startswith("collapse kept, through") else 1), (program, mode, test)
            for _, w in want.iterrows():
                assert snap["relocated"] == bool(w.relocated) and snap["moved"] == w.moved, (program, mode, test)
                assert snap["size"] == w["size"], (program, mode, test)
                assert (snap["depth_m"] is None) == pd.isna(w.depth_m), (program, mode, test)
                assert snap["depth_m"] is None or abs(snap["depth_m"] - w.depth_m) < 1e-6, (program, mode, test)
            if (program, test) in SAVED:
                check_saved(mine, program, mode, test)
            work = tmp / f"{mode}-{k}"
            work.mkdir()
            theirs = (growclust_original if program == "GrowClust" else hypodd_original)(times, opts, work)
            runs = {"seis": mine, "original": theirs}
            if program == "HypoDD":  # what hypoDD's log warns of
                log = (work / "hypoDD.log").read_text(errors="replace") if (work / "hypoDD.log").exists() else ""
                WARNINGS[f"{mode}, {test}"] = sorted({line.strip() for line in log.splitlines() if "warning" in line.lower()})
            if program == "GrowClust" and UPSTREAM is not None:
                o = grow_options | opts
                params = dict(distmax=o["distmax"] / 1000, distmax2=o["distmax2"] / 1000, rmedmax=o["rmedmax"],
                              vshiftmax=o.get("vshiftmax", 2000) / 1000, hshiftmax=o.get("hshiftmax", 2000) / 1000)
                key = tuple(sorted(params.items()))
                if key not in builds:
                    builds[key] = {opt: build_upstream(params, tmp / f"upstream-{len(builds)}{opt}", opt)
                                   for opt in ("-O3", "-O0")}
                for opt, field in (("-O3", "upstream_growclust"), ("-O0", "upstream_growclust_O0")):
                    (work / opt).mkdir()
                    other = growclust_original(times, opts, work / opt, binary=builds[key][opt])
                    if opt == "-O3":
                        runs["unmodified original"] = other
                    report[field][f"{mode}, {test}"] = (
                        (work / "out.growclust_cat").read_bytes() == (work / opt / "out.growclust_cat").read_bytes())
            if program == "GrowClust" and f64_bin is not None:
                (work / "f64").mkdir()
                runs["double-precision original"] = growclust_original(times, opts, work / "f64", binary=f64_bin)
            if program == "HypoDD" and O0 is not None:
                os.environ["SEIS_BIN_DIR"] = str(O0)
                (work / "O0").mkdir()
                try:
                    hypodd_original(times, opts, work / "O0")
                finally:
                    os.environ["SEIS_BIN_DIR"] = str(BIN)
                o3, o0 = (f.read_bytes() if f.exists() else None for f in (work / "hypoDD.reloc", work / "O0" / "hypoDD.reloc"))
                report["hypodd_O0"][f"{mode}, {test}"] = o3 == o0
            if program == "HypoDD":
                # the experiments: seis on the original's input files, and hypoDD in double precision
                runs["seis on the original's files"] = seis_on_files(work)
                if HDD_F64 is not None:
                    os.environ["SEIS_BIN_DIR"] = str(HDD_F64)
                    (work / "f64").mkdir()
                    try:
                        runs["double-precision original"] = hypodd_original(times, opts, work / "f64")
                    finally:
                        os.environ["SEIS_BIN_DIR"] = str(BIN)
            for run, table in runs.items():
                events.append(table.assign(program=program, mode=mode, test=test, run=run))
                tests.append(dict(program=program, mode=mode, test=test, run=run, **snapshot(table, program)))

    # GrowClust, the two runs with the delays that keep the collapse: what moves the collapse 9.3 m
    # from seis's in both builds of the original. (1) seis on the fine model the original writes and
    # traces its rays in (vzfine.txt, interfaces at whole metres; seis's GrowClust PORTING.md,
    # deviation 2), read with the original's datum (the mean elevation of its station list). (2) The
    # originals given the differential times and coefficients as the wrapper prints them.
    if f64_bin is not None:
        def against(a, b):
            a, b = a.set_index("event_id").loc[b.event_id], b.set_index("event_id")
            both = a.relocated & b.relocated
            h = pd.Series([distance(a.latitude[e], a.longitude[e], b.latitude[e], b.longitude[e]) * 1000
                           for e in b.index], index=b.index)[both]
            z = (a.depth - b.depth).abs()[both]
            others = [e for e in h.index if e != COLLAPSE]
            return dict(same_relocated=bool((a.relocated == b.relocated).all()),
                        same_clusters=partition(a.reset_index()) == partition(b.reset_index()),
                        collapse_horizontal_m=float(h.get(COLLAPSE, np.nan)), collapse_depth_m=float(z.get(COLLAPSE, np.nan)),
                        others_largest_horizontal_m=float(h[others].max()), others_largest_depth_m=float(z[others].max()))

        deviation2 = []
        for test in ("collapse kept", "vshiftmax=3072"):
            mode, times = "combined", inputs["combined"]
            opts = next(o for program, name, o in TESTS[mode] if program == "GrowClust" and name == test)
            w = Path(tempfile.mkdtemp(dir=tmp))
            single = growclust_original(times, opts, w)
            datum = float(pd.read_csv(w / "stlist.txt", sep=r"\s+", header=None)[3].mean())
            fine = sio.read_velocity_model(w / "vzfine.txt", format="growclust.vzmodel", datum=datum, vpvs_factor=0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = grow.relocate_tables(ev, inv, fine, differential_times=times, **(grow_options | opts))
            on_fine = r[["event_id", "relocated", "cluster", "latitude", "longitude", "depth"]].assign(
                cluster=lambda x: x.cluster.where(x.relocated))
            runs = {"seis": seis_run("GrowClust", times, opts), "original": single,
                    "double-precision original": growclust_original(times, opts, Path(tempfile.mkdtemp(dir=tmp)), f64_bin),
                    "seis on the original's fine model": on_fine,
                    "original, inputs as the wrapper prints them": growclust_original(
                        times, opts, Path(tempfile.mkdtemp(dir=tmp)), full=False),
                    "double-precision original, inputs as the wrapper prints them": growclust_original(
                        times, opts, Path(tempfile.mkdtemp(dir=tmp)), f64_bin, full=False)}
            for run, base in (("double-precision original", "seis"), ("original", "seis"),
                              ("original", "double-precision original"),
                              ("seis on the original's fine model", "double-precision original"),
                              ("original, inputs as the wrapper prints them", "seis"),
                              ("double-precision original, inputs as the wrapper prints them", "double-precision original")):
                deviation2.append(dict(mode=mode, test=test, run=run, against=base, **against(runs[run], runs[base])))
        pd.DataFrame(deviation2).to_csv(OUT / "oracle_growclust_inputs.csv", index=False)

    # GrowClust: the smallest vshiftmax (whole metres) at which the collapse joins a cluster, and
    # at which all seven events merge, for each program (bisection; merging grows with the limit).
    def merges(binary, times, v):
        opts = dict(vshiftmax=v)
        if binary == "seis":
            r = seis_run("GrowClust", times, opts)
        else:
            w = Path(tempfile.mkdtemp(dir=tmp))
            r = growclust_original(times, opts, w, binary=binary)
        r = r.set_index("event_id")
        largest = r[r.relocated].groupby("cluster").size().max()
        return bool(r.relocated[COLLAPSE]), int(largest)

    def smallest(binary, times, condition, low=2000, high=8000):
        assert not condition(merges(binary, times, low)) and condition(merges(binary, times, high))
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (low, mid) if condition(merges(binary, times, mid)) else (mid, high)
        return high

    thresholds = []
    programs = {"seis": "seis", "original": None} | ({"double-precision original": f64_bin} if f64_bin else {})
    for mode, times in inputs.items():
        for name, binary in programs.items():
            thresholds.append(dict(mode=mode, run=name,
                                   collapse_joins_m=smallest(binary, times, lambda r: r[0]),
                                   all_seven_m=smallest(binary, times, lambda r: r[1] >= 7)))
    thresholds = pd.DataFrame(thresholds)
    thresholds.to_csv(OUT / "oracle_thresholds.csv", index=False)

    # HypoDD: every starting depth moved by the same few metres, in both programs
    shifted = []
    for mode, test, opts in (("catalog", "primary", dict(remove_airquakes=True)),
                             ("combined", "collapse kept", dict(remove_airquakes=False))):
        times = inputs[mode]
        for shift in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
            c = cat.copy()
            for e in c.events:
                o = e.preferred_origin()
                o.depth = o.depth + shift
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = hdd.relocate_tables(c, inv, model, differential_times=times, **(dd_options | opts))
            w = Path(tempfile.mkdtemp(dir=tmp))
            kinds = times.kind if "kind" in times else pd.Series("ct", index=times.index)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref_hdd.relocate(c, inv, model, catalog_dt=times[kinds.eq("ct")],
                                 cross_dt=times[kinds.eq("cc")] if kinds.eq("cc").any() else None, workdir=w,
                                 **(dd_options | opts))
            f = w / "hypoDD.reloc"
            rel = _read_reloc(f) if f.exists() and f.stat().st_size else pd.DataFrame(columns=["number", "depth"])
            a = a.set_index("event_id")
            for run, n, collapse, depths in (
                    ("seis", int(a.relocated.sum()), bool(a.relocated[COLLAPSE]), a.depth[a.relocated]),
                    ("original", len(rel), numbers[COLLAPSE] in set(rel.number), rel.depth * 1000 - 3100)):
                shifted.append(dict(mode=mode, test=test, shift_m=shift, run=run, relocated=n, collapse_relocated=collapse,
                                    median_depth_m=float(np.median(depths)) if len(depths) else None))
    shifted = pd.DataFrame(shifted)
    shifted.to_csv(OUT / "oracle_depth_shifts.csv", index=False)

    # HypoDD, catalog, primary: both programs restarted from each program's positions after the
    # four iterations of the first set (the three events left; catalog origin times), for the
    # four iterations of the second set
    first, second = [(4, *schedule[0][1:])], [(4, *schedule[1][1:])]
    times = inputs["catalog"]
    w = Path(tempfile.mkdtemp(dir=tmp))
    states = {"original": hypodd_original(times, dict(iterations=first), w).set_index("event_id"),
              "seis": seis_run("HypoDD", times, dict(iterations=first)).set_index("event_id")}
    restarts = []
    for state, positions in states.items():
        kept = list(positions.index[positions.relocated])
        c = cat.copy()
        c.events = [e for e in c.events if str(e.resource_id) in kept]
        for e in c.events:
            o, r = e.preferred_origin(), positions.loc[str(e.resource_id)]
            o.latitude, o.longitude, o.depth = float(r.latitude), float(r.longitude), float(r.depth)
        dt = times[times.event_id_1.isin(kept) & times.event_id_2.isin(kept)]
        back = {v: k for k, v in event_numbers(c).items()}
        w = Path(tempfile.mkdtemp(dir=tmp))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = hdd.relocate_tables(c, inv, model, differential_times=dt, **(dd_options | dict(iterations=second)))
            ref_hdd.relocate(c, inv, model, catalog_dt=dt, workdir=w, **(dd_options | dict(iterations=second)))
        f = w / "hypoDD.reloc"
        rel = _read_reloc(f) if f.exists() and f.stat().st_size else pd.DataFrame(columns=["number", "depth"])
        theirs = {back[int(n)]: d * 1000 - 3100 for n, d in zip(rel.number, rel.depth)}
        a = a.set_index("event_id")
        for eid in kept:
            restarts.append(dict(state=state, event_id=eid, seis_relocated=bool(a.relocated[eid]),
                                 seis_depth_m=float(a.depth[eid]) if a.relocated[eid] else None,
                                 original_relocated=eid in theirs, original_depth_m=theirs.get(eid)))
    restarts = pd.DataFrame(restarts)
    restarts.to_csv(OUT / "oracle_restarts.csv", index=False)

    # HypoDD, SVD as specified, without the events the original's log reports as air quakes in
    # the first iteration: both programs cut after each iteration; after the first, also the
    # double-precision build, seis on the original's files, and LSQR
    def airquakes(key):
        return sorted({int(line.split()[-1]) for line in WARNINGS[key] if "negative depth" in line})

    first = airquakes("catalog, schedule through 1")
    assert first == airquakes("combined, schedule through 1"), "the same air quakes with both data sets"
    gone = {by_number[n] for n in first}
    c = cat.copy()
    c.events = [e for e in c.events if str(e.resource_id) not in gone]
    back = {v: k for k, v in event_numbers(c).items()}

    def original_on(dt, opts, w, binary=None):
        kinds = dt.kind if "kind" in dt else pd.Series("ct", index=dt.index)
        os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref_hdd.relocate(c, inv, model, catalog_dt=dt[kinds.eq("ct")],
                                 cross_dt=dt[kinds.eq("cc")] if kinds.eq("cc").any() else None, workdir=w, **opts)
        finally:
            os.environ["SEIS_BIN_DIR"] = str(BIN)
        f = w / "hypoDD.reloc"
        rel = _read_reloc(f) if f.exists() and f.stat().st_size else pd.DataFrame(columns=["number", "latitude", "longitude", "depth"])
        log = (w / "hypoDD.log").read_text(errors="replace")
        return (rel.assign(event_id=[back[int(n)] for n in rel.number], depth=rel.depth * 1000 - 3100).set_index("event_id"),
                sorted({line.strip() for line in log.splitlines() if "warning" in line.lower()}), log)

    def system(log):
        """The size of the first iteration's system and its added mean-shift rows, as hypoDD logs them."""
        size = re.search(r"decomposition of G \(\s*(\d+)x\s*(\d+) matrix\)", log)
        extra = re.search(r"extra rows added to make mean shift zero:\s*(\d+)", log)
        return dict(system_rows=int(size[1]) if size else None, system_columns=int(size[2]) if size else None,
                    mean_shift_rows=int(extra[1]) if extra else None)

    start = ev.set_index("event_id")

    def moved(t):
        """Each program's shift of the relocated events from their starting (catalog) positions."""
        ids = [e for e in t.index if e in start.index]
        h = [distance(t.latitude[e], t.longitude[e], start.latitude[e], start.longitude[e]) * 1000 for e in ids]
        z = [abs(t.depth[e] - start.depth[e]) for e in ids]
        return dict(smallest_horizontal_shift_m=min(h) if ids else None, largest_horizontal_shift_m=max(h) if ids else None,
                    smallest_depth_shift_m=min(z) if ids else None, largest_depth_shift_m=max(z) if ids else None)

    def largest(a, b):
        ids = [e for e in b.index if e in a.index]
        h = [distance(a.latitude[e], a.longitude[e], b.latitude[e], b.longitude[e]) * 1000 for e in ids]
        z = [abs(a.depth[e] - b.depth[e]) for e in ids]
        return dict(both=len(ids), largest_horizontal_m=max(h) if ids else None, largest_depth_m=max(z) if ids else None)

    without = []
    for mode, times in inputs.items():
        dt = times[~times.event_id_1.isin(gone) & ~times.event_id_2.isin(gone)]
        for solver, n in [("svd", n) for n in range(1, 9)] + [("lsqr", 1)]:
            prefix = [(min(n, 4), *schedule[0][1:])] + ([(n - 4, *schedule[1][1:])] if n > 4 else [])
            opts = dd_options | dict(remove_airquakes=True, solver=solver, iterations=prefix)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mine = hdd.relocate_tables(c, inv, model, differential_times=dt, **opts).set_index("event_id")
            mine = mine[mine.relocated]
            w = Path(tempfile.mkdtemp(dir=tmp))
            theirs, logged, log = original_on(dt, opts, w)
            row = dict(mode=mode, solver=solver, through=n, seis_relocated=len(mine), original_relocated=len(theirs),
                       original_warnings=len(logged), **largest(mine, theirs))
            if n == 1:
                row |= system(log) if solver == "svd" else {}
                row |= {f"seis from the start: {k}": v for k, v in moved(mine).items()}
                row |= {f"original from the start: {k}": v for k, v in moved(theirs).items()}
            if solver == "svd" and n == 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    files = hdd.relocate_tables(**hdd.io.read_inputs(w / "hypoDD.inp"))
                files = files.assign(event_id=files.event_id.astype(int).map(back), depth=files.depth - 3100)
                row |= {f"seis on the original's files vs seis: {k}": v
                        for k, v in largest(files.set_index("event_id"), mine).items()}
                if HDD_F64 is not None:
                    w2 = Path(tempfile.mkdtemp(dir=tmp))
                    row |= {f"double-precision original vs original: {k}": v
                            for k, v in largest(original_on(dt, opts, w2, HDD_F64)[0], theirs).items()}
            without.append(row)
    without = pd.DataFrame(without)
    without.to_csv(OUT / "oracle_without_airquakes.csv", index=False)
    report["without_first_airquakes"] = dict(removed=sorted(gone), kept=sorted(back.values()))

events = pd.concat(events, ignore_index=True)
events.to_csv(OUT / "oracle_events.csv", index=False)
tests = pd.DataFrame(tests)
tests.to_csv(OUT / "oracle_tests.csv", index=False)

# Per test: the original (and the experiments) against seis
rows = []
PAIRS = [("seis", "original"), ("seis", "double-precision original"), ("seis", "seis on the original's files"),
         ("original", "double-precision original"), ("original", "seis on the original's files")]
for (program, mode, test), g in events.groupby(["program", "mode", "test"], sort=False):
    for base, other in PAIRS:
        a, b = (g[g.run == r].set_index("event_id") for r in (base, other))
        if len(a) and len(b):
            rows.append(dict(program=program, mode=mode, test=test, base=base, against=other, **compare(a, b)))
comparison = pd.DataFrame(rows)
comparison.to_csv(OUT / "oracle_comparison.csv", index=False)


# The tables of the page from each run (scripts/01_pairs.py's geometry and changes)
dd_paper = pd.read_csv(OUT / "pechmann.csv").set_index("solution").loc["Double difference"]
offsets = ["east", "north", "relative_depth"]


def geometry(result):
    r = result.set_index("event_id")
    moved = r[r.relocated]
    main = r.loc[COLLAPSE]
    members = moved[moved.cluster.eq(main.cluster)].copy() if main.relocated else moved.iloc[:0].copy()
    for col in offsets:
        members[col] = np.nan
    for eid, row in members.iterrows():
        metres, az, _ = gps2dist_azimuth(main.latitude, main.longitude, row.latitude, row.longitude)
        members.loc[eid, offsets] = [metres / 1000 * np.sin(np.radians(az)), metres / 1000 * np.cos(np.radians(az)),
                                     (row.depth - main.depth) / 1000]
    rows = []
    for cluster, g in moved.groupby("cluster"):
        coords = list(zip(g.latitude, g.longitude))
        anchored = COLLAPSE in g.index
        rows.append(dict(cluster=cluster, n=len(g), ids=" ".join(g.index.str.split("/").str[-1]),
                         horizontal_extent=max((distance(*p, *q) for p, q in combinations(coords, 2)), default=None),
                         depth_range=(g.depth.max() - g.depth.min()) / 1000,
                         max_delta_z=members.relative_depth.abs().max() if anchored else None,
                         paper_horizontal_km=distance(main.latitude, main.longitude, dd_paper.latitude,
                                                      dd_paper.longitude) if anchored else None,
                         collapse_depth=main.depth / 1000 + 3.1 if anchored else None))
    return rows, members


geo, groups = [], {}
for (program, mode, test, run), g in events.groupby(["program", "mode", "test", "run"], sort=False):
    if test in ("primary", "collapse kept", "LSQR"):
        rows, members = geometry(g)
        geo += [dict(program=program, mode=mode, test=test, run=run, **row) for row in rows]
        groups[program, test, run, mode] = members
pd.DataFrame(geo).to_csv(OUT / "oracle_geometry.csv", index=False)
changes = []
for (program, test, run, mode), a in groups.items():
    if mode == "catalog":
        b = groups[program, test, run, "combined"]
        delta = (b[offsets] - a[offsets]).dropna()
        row = dict(program=program, test=test, run=run, common=len(delta),
                   median_horizontal_change_km=float(np.hypot(delta.east, delta.north).median()) if len(delta) else None)
        if run == "seis" and (program, test, "original", mode) in groups:
            # over the events the original's cluster keeps in both data sets
            theirs = (groups[program, test, "original", "combined"][offsets]
                      - groups[program, test, "original", "catalog"][offsets]).dropna().index
            d = delta.loc[delta.index.intersection(theirs)]
            row |= dict(common_with_original=len(d), median_horizontal_change_km_over_original_members=float(
                np.hypot(d.east, d.north).median()) if len(d) else None)
        changes.append(row)
pd.DataFrame(changes).to_csv(OUT / "oracle_changes.csv", index=False)

report["comparison"] = comparison.astype(object).where(comparison.notna(), None).to_dict(orient="records")
report["hypodd_warnings"] = WARNINGS
# seis's GrowClust tolerance against the single-precision original (its PORTING.md, "Tolerances",
# synthetic data): the same events relocated, 90 % of cluster sizes equal, p90 within 10 m and 20 m
tol = []


def val(x):
    """None for a missing value (no event relocated by both runs)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def within(program, r):
    """seis's tolerance for ``program`` applied to one comparison row."""
    if program == "GrowClust":
        return bool(r.same_relocated and r.same_cluster_sizes and (val(r.p90_horizontal_m) or 0) <= 10
                    and (val(r.p90_depth_m) or 0) <= 20)
    return bool(r.same_relocated and (val(r.largest_horizontal_m) or 0) < 6.7 and (val(r.largest_depth_m) or 0) < 7.8)


for r in comparison[(comparison.program == "GrowClust") & (comparison.base == "seis")
                    & (comparison.against == "original")].itertuples():
    h, z = val(r.p90_horizontal_m), val(r.p90_depth_m)
    met = within("GrowClust", r)
    tol.append(dict(criterion=f"GrowClust {r.mode}, {r.test}: same events, cluster sizes, p90 horizontal and depth",
                    tolerance="same, same (90 %), <= 10 m, <= 20 m",
                    observed=[bool(r.same_relocated), bool(r.same_cluster_sizes), h, z], met=met))
for r in comparison[(comparison.program == "HypoDD") & (comparison.base == "seis")
                    & (comparison.against == "original")].itertuples():
    h, z = val(r.largest_horizontal_m), val(r.largest_depth_m)
    tol.append(dict(criterion=f"HypoDD {r.mode}, {r.test}: same events, largest horizontal and depth",
                    tolerance="same, LSQR caps of seis's tests on HypoDD's example 1: < 6.7 m, < 7.8 m",
                    observed=[bool(r.same_relocated), h, z], met=within("HypoDD", r)))
report["tolerances"] = tol


# The verdicts, from the comparisons (CONTRIBUTING.md, "Oracles")
def rows_of(program, against, primary=None):
    c = comparison[(comparison.program == program) & (comparison.base == "seis") & (comparison.against == against)]
    return c if primary is None else c[c.test.eq("primary") == primary]


def met(program, rows):
    """seis's tolerance against the single-precision original, run by run (the records above)."""
    by = {t["criterion"].split(":")[0]: t["met"] for t in tol}
    return rows.apply(lambda r: by[f"{program} {r['mode']}, {r.test}"], axis=1)


def verdict(program, rows):
    ok = met(program, rows)
    if ok.all():
        return "agrees within tolerance"
    # the double-precision build of the original: does it reproduce seis, within the same
    # tolerance (and with seis's clusters, for GrowClust), in every run where the original does not?
    f64 = rows_of(program, "double-precision original").set_index(["mode", "test"])
    beyond = rows[~ok.to_numpy()].set_index(["mode", "test"]).index
    if len(f64) and all(k in f64.index and within(program, f64.loc[k])
                        and (program != "GrowClust" or f64.loc[k].same_clusters) for k in beyond):
        return "differs: documented deviation"
    return "differs: not explained"


status = pd.read_csv(OUT / "cluster_status.csv")
b1 = status[(status["mode"] == "combined") & status.remove_airquakes]
original_b1 = rows_of("HypoDD", "original", primary=True)
original_b1 = original_b1[original_b1["mode"] == "combined"]
report["verdicts"] = {
    "GrowClust, as specified": verdict("GrowClust", rows_of("GrowClust", "original", primary=True)),
    "GrowClust, collapse kept and controls": verdict("GrowClust", rows_of("GrowClust", "original", primary=False)),
    "HypoDD": verdict("HypoDD", rows_of("HypoDD", "original")),
    # B1: seis reports the cluster as relocated (status 0) where the original writes no relocation
    "HypoDD, cluster status (B1)": "differs: seis defect"
    if (b1.status.eq("relocated").all() and b1.relocated.eq(0).all() and original_b1.other_relocated.eq(0).all())
    else "differs: not explained",
    "correlation delays": "none: no original program"}
report["builds"] = dict(
    xcordata="GrowClust's xcordata.txt: dt and rxcor with %.17g (an in-memory copy of the wrapper's "
             "write_inputs); the runs 'inputs as the wrapper prints them': %.5f and %.4f, bbe14a0's",
    growclust="SEIS_BIN_DIR/growclust: seis's reference build of its vendored GrowClust (CMake Release, -O3)",
    upstream="GROWCLUST_UPSTREAM_SRC compiled with gfortran -O3 -mcmodel=medium, and -O0, per parameter set",
    double_precision=(STUDY / "build/growclust_f64/flags.txt").read_text().strip() if f64_bin else None,
    hypodd="SEIS_BIN_DIR/hypoDD: HypoDD 2.1b, seis's reference build (CMake Release, -O3)",
    hypodd_O0="HYPODD_O0_BIN_DIR/hypoDD, the same source built with -O0" if O0 else None,
    hypodd_f64="HYPODD_F64_BIN_DIR/hypoDD, the same source built with -O3 -fdefault-real-8 -fdefault-double-8"
    if HDD_F64 else None)
save("oracle_relocation", report)
pd.set_option("display.width", 250)
print(comparison.to_string())
print(thresholds.to_string())
print(shifted.to_string())
print(restarts.to_string())
print(pd.DataFrame(changes).to_string())
print({k: all(v.values()) if v else None for k, v in report.items() if k.startswith(("upstream", "hypodd"))})
