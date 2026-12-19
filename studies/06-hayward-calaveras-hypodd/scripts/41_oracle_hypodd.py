# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the relocations: the original hypoDD on both examples, compared with seis.

hypoDD (HypoDD 2.1b, from SEIS_BIN_DIR, run as a black box: seis's HypoDD is clean room, and
the original's source is never read) runs in a copy of each example's dt.cc, dt.ct, event.sel
and station.sel, with the example's hypoDD.inp (cluster 1, CID 1) and with the copy that seis
read (CID 0, every cluster; scripts/01_compare.py then keeps cluster 1). seis's relocations are
recomputed as scripts/01_compare.py computes them and must reproduce results/<example>.csv.

Then every criterion of seis's own oracle tests of these examples (crates/seis-hypodd/tests/
oracle.rs, PORTING.md "Differential results and tolerances") is evaluated, the depth
compression of example 2 is followed iteration by iteration (hypoDD writes each iteration's
hypoDD.reloc.001.NNN; seis is run with its iteration sets cut to N), and the weights of each
differential time are compared with a distance taper: those hypoDD.res gives for iteration 12
(a run cut to 12 iterations) and for the last iteration, against the pair's separation at the
locations the iteration starts from (hypoDD.reloc.001.NNN of the iteration before), and seis's
weights of iteration 12 (its residual table). When HYPODD_F64_BIN_DIR names hypoDD built with
-fdefault-real-8 -fdefault-double-8 (an experiment for study 12), one iteration of each example
is run with both builds.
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
from scipy.optimize import curve_fit
import seis.locate.hypodd as hdd
from seis.locate.hypodd._catalog import checked_differential_times, collect, differential_time_columns, events_input
from seis.locate.hypodd.core import _HYPODD_KEYWORDS

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
EXAMPLES = {"Hayward": STUDY / "data/hypodd/example1", "Calaveras": STUDY / "data/hypodd/example2"}
INPUTS = ("dt.cc", "dt.ct", "event.sel", "station.sel")
BIN = Path(os.environ.get("SEIS_BIN_DIR", "")) / "hypoDD"
# Optional: the same program built without optimisation (-O0; REPRODUCE.md), to check that the
# results do not depend on the build's -O3.
O0 = Path(os.environ.get("HYPODD_O0_BIN_DIR", "/nonexistent")) / "hypoDD"
# Optional, an experiment for study 12: hypoDD built with -fdefault-real-8 -fdefault-double-8
# (REPRODUCE.md; compiler flags only, its source unread), run for one iteration of each example.
F64 = Path(os.environ.get("HYPODD_F64_BIN_DIR", "/nonexistent")) / "hypoDD"
if not BIN.is_file():
    raise SystemExit("set SEIS_BIN_DIR to the reference programs with hypoDD (seis's scripts/build_reference.sh with SEIS_HYPODD=ON)")
M_PER_DEG = 111_195.0  # as seis's oracle tests (crates/seis-hypodd/tests/oracle.rs)
RELOC = "id lat lon depth x y z ex ey ez yr mo dy hr mi sc mag nccp nccs nctp ncts rcc rct cid".split()
SWEEP = [1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 15, 18, 20, 22, 25]  # example 2's iterations followed


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- hypoDD.inp ------------------------------------------------------------------------------
def active(lines):
    """Indices of the lines hypoDD reads (not comments, not blank)."""
    return [i for i, s in enumerate(lines) if s.strip() and not s.startswith("*")]


def with_cid(text, cid):
    lines = text.splitlines()
    last = active(lines)[-1]
    assert lines[last].strip() in ("0", "1"), lines[last]
    lines[last] = str(cid)
    return "\n".join(lines) + "\n"


def cut(text, n):
    """hypoDD.inp with its iteration sets cut to n iterations in all (NSET and NITER changed)."""
    lines = text.splitlines()
    idx = active(lines)
    assert lines[idx[0]].strip() == "hypoDD_2"
    head = idx[12]  # ISTART ISOLV IAQ NSET, after the 9 file names and two parameter lines
    f = lines[head].split()
    nset = int(f[3])
    kept, left = [], n
    for i in idx[13:13 + nset]:
        if left <= 0:
            lines[i] = None
            continue
        g = lines[i].split()
        g[0] = str(min(int(g[0]), left))
        left -= int(g[0])
        lines[i] = "  ".join(g)
        kept.append(i)
    assert left <= 0, f"only {n - left} iterations in the control"
    f[3] = str(len(kept))
    lines[head] = "  ".join(f)
    return "\n".join(s for s in lines if s is not None) + "\n"


def no_cutoffs(text):
    """hypoDD.inp with no distance cutoff in any iteration set (WDCC and WDCT -999)."""
    lines = text.splitlines()
    idx = active(lines)
    nset = int(lines[idx[12]].split()[3])
    for i in idx[13:13 + nset]:
        g = lines[i].split()
        g[4] = g[8] = "-999"
        lines[i] = "  ".join(g)
    return "\n".join(lines) + "\n"


def run_hypodd(src, tmp, name, control, binary=BIN):
    run = Path(tmp) / name
    run.mkdir()
    for f in INPUTS:
        shutil.copyfile(src / f, run / f)
    (run / "hypoDD.inp").write_text(control)
    proc = subprocess.run([str(binary), "hypoDD.inp"], cwd=run, capture_output=True, text=True, timeout=3600)
    if proc.returncode or not (run / "hypoDD.reloc").stat().st_size:
        raise RuntimeError(f"hypoDD failed in {name}: {proc.stderr[-500:]}")
    return run


def read_reloc(path, columns=RELOC):
    """hypoDD.reloc (or an iteration's hypoDD.reloc.001.NNN): depth in m, the origin time."""
    t = pd.read_csv(path, sep=r"\s+", header=None)
    t.columns = columns[:t.shape[1]]
    t = t.set_index("id")
    t["depth"] = t.depth * 1000
    if "sc" in t:
        t["time"] = pd.to_datetime(dict(year=t.yr, month=t.mo, day=t.dy, hour=t.hr, minute=t.mi)) + pd.to_timedelta(t.sc, unit="s")
    return t.rename(columns=dict(lat="latitude", lon="longitude"))


def read_res(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names="station dt id_1 id_2 kind qual residual_ms weight offset_m".split())


# --- seis, as scripts/01_compare.py runs it -------------------------------------------------
def seis_inputs(src, text=None):
    """read_inputs on the copy of hypoDD.inp (or of text) with CID 0, as scripts/01_compare.py
    reads it."""
    control = with_cid(text or (src / "hypoDD.inp").read_text(), 0)
    with tempfile.TemporaryDirectory() as work:
        for name in INPUTS:
            (Path(work) / name).symlink_to((src / name).resolve())
        (Path(work) / "hypoDD.inp").write_text(control)
        return hdd.io.read_inputs(Path(work) / "hypoDD.inp")


def cut_sets(sets, n):
    out, left = [], n
    for row in sets:
        if left <= 0:
            break
        r = row.copy()
        r[0] = min(row[0], left)
        left -= r[0]
        out.append(r)
    return np.array(out)


def seis_run(kw, n=None):
    """seis's relocation (cluster 1, relocated events), its iteration sets cut to n."""
    if n is not None:
        kw = {**kw, "iterations": cut_sets(kw["iterations"], n)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = hdd.relocate_tables(**kw)
    a = t[(t.status == 0) & (t.cluster == 1)].set_index("event_id")
    a.index = a.index.astype(int)
    return a


def seis_residuals(kw, n):
    """seis's residual table after n iterations (relocate_arrays on the inputs relocate_tables
    builds), with event ids and station codes."""
    inputs = collect(events_input(kw["catalog"]), kw["stations"], read_picks=False)
    data, _ = differential_time_columns(checked_differential_times(kw["differential_times"]), inputs)
    opts = {k: kw[k] for k in _HYPODD_KEYWORDS if k in kw} | {"iterations": cut_sets(kw["iterations"], n)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = hdd.relocate_arrays(inputs.events, inputs.stations, kw["velocity_model"],
                                catalog_dt=data.get("ct"), cross_dt=data.get("cc"), **opts)
    res = pd.DataFrame({k: np.asarray(v) for k, v in r["residuals"].items()})
    ids = np.asarray(inputs.event_ids).astype(int)
    codes = np.asarray(inputs.codes)
    return res.assign(id_1=ids[res.event_1], id_2=ids[res.event_2], station=codes[res.station])


# --- Comparisons -----------------------------------------------------------------------------
def offsets(a, b):
    """East, north and depth differences in m on a common local tangent plane, as
    scripts/01_compare.py computes them (b is the reference)."""
    scale = 111190
    return np.column_stack([(a.longitude - b.longitude) * scale * np.cos(np.radians(b.latitude.mean())),
                            (a.latitude - b.latitude) * scale, a.depth - b.depth])


def study_metrics(a, b):
    """The study's numbers (scripts/01_compare.py and 03_depth_scale.py) for a against b."""
    ids = b.index.intersection(a.index)
    a, b = a.loc[ids], b.loc[ids]
    delta = offsets(a, b)
    shift = delta.mean(axis=0)
    error = np.linalg.norm(delta - shift, axis=1)
    lat0 = np.radians(b.latitude.mean())

    def centred(t):
        x = (t.longitude - t.longitude.mean()) * M_PER_DEG * np.cos(lat0)
        y = (t.latitude - t.latitude.mean()) * M_PER_DEG
        return x.to_numpy(), y.to_numpy(), (t.depth - t.depth.mean()).to_numpy()

    (sx, sy, sz), (rx, ry, rz) = centred(a), centred(b)
    slope = float((sz * rz).sum() / (rz * rz).sum())
    dz = sz - rz
    return dict(matched=len(ids), centroid_m=float(np.linalg.norm(shift)), relative_median_m=float(np.median(error)),
                relative_p99_m=float(np.percentile(error, 99)), relative_max_m=float(error.max()),
                depth_slope=slope, median_abs_east_m=float(np.median(np.abs(sx - rx))),
                median_abs_north_m=float(np.median(np.abs(sy - ry))),
                depth_quartiles_m=[float(q) for q in np.percentile(dz, [25, 50, 75])],
                median_abs_depth_m=float(np.median(np.abs(dz))),
                median_abs_depth_after_scale_m=float(np.median(np.abs(sz - slope * rz)))), error


def location_stats(oracle, seis):
    """seis's oracle tests' location statistics: latitude, longitude and depth differences (not
    centred), horizontal and vertical, RMS, maximum and median."""
    ids = oracle.index.intersection(seis.index)
    o, s = oracle.loc[ids], seis.loc[ids]
    lat0 = np.radians(o.latitude.mean())
    h = np.hypot((o.longitude - s.longitude) * M_PER_DEG * np.cos(lat0), (o.latitude - s.latitude) * M_PER_DEG)
    z = (o.depth - s.depth).abs()
    return dict(events=len(ids), oracle_events=len(oracle), seis_events=len(seis),
                rms_h_m=float(np.sqrt((h ** 2).mean())), rms_z_m=float(np.sqrt((z ** 2).mean())),
                max_h_m=float(h.max()), max_z_m=float(z.max()), median_h_m=float(np.median(h)),
                median_z_m=float(np.median(z)))


def column_stats(oracle, seis):
    """Origin times beyond half the oracle's print resolution (0.01 s, 0.02 s from 17 h on),
    used-observation counts (relative to the oracle's) and the RMS columns, as seis's tests."""
    ids = oracle.index.intersection(seis.index)
    o, s = oracle.loc[ids], seis.loc[ids]
    res = np.where(o.hr >= 17, 0.02, 0.01)
    dt = np.abs((o.time - s.time).dt.total_seconds()) - 0.5 * res
    counts = max(float((np.abs(o[a] - s[b]) / np.maximum(o[a], 1)).max())
                 for a, b in [("nccp", "n_cc_p"), ("nccs", "n_cc_s"), ("nctp", "n_ct_p"), ("ncts", "n_ct_s")])
    rms = max(float(np.abs(o[a].where(o[a] != -9) - s[b]).max()) for a, b in [("rcc", "rms_cc"), ("rct", "rms_ct")])
    return dict(time_beyond_half_resolution_s=float(np.maximum(dt, 0).max()), counts_relative=counts, rms_s=rms)


def error_ratios(oracle, seis, minimum=0.0):
    """The oracle's errors (printed to 0.1 m) over seis's (east, north, depth), for oracle errors
    of at least `minimum` m. seis gives the larger horizontal error, the smaller and the azimuth
    of the larger (90: east)."""
    ids = oracle.index.intersection(seis.index)
    o, s = oracle.loc[ids], seis.loc[ids]
    east_max = s.azimuth_max_horizontal_uncertainty == 90
    ex = np.where(east_max, s.max_horizontal_uncertainty, s.min_horizontal_uncertainty)
    ey = np.where(east_max, s.min_horizontal_uncertainty, s.max_horizontal_uncertainty)
    r = np.concatenate([o.ex / ex, o.ey / ey, o.ez / s.depth_uncertainty])
    keep = np.concatenate([o.ex, o.ey, o.ez]) >= minimum
    return np.sort(r[keep])


def centred_depths(a, b):
    """Slope and median |difference| of a's centred depths on b's (as seis#37's comparison)."""
    ids = b.index.intersection(a.index)
    sz, rz = a.depth[ids].to_numpy(), b.depth[ids].to_numpy()
    sz, rz = sz - sz.mean(), rz - rz.mean()
    return len(ids), float((sz * rz).sum() / (rz * rz).sum()), float(np.median(np.abs(sz - rz)))


KINDS = {1: "cc P", 2: "cc S", 3: "ct P", 4: "ct S"}


def weight_table(run, n, row):
    """hypoDD.res of a run whose last iteration is n, with the weight over the input weight and
    the set's type weight (ratio), and u: the pair's separation at the locations iteration n
    starts from (the X, Y, Z of hypoDD.reloc.001.<n-1>, m) over the set's distance cutoff. row is
    the set: NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT (m) DAMP. The rows kept are those
    whose residual weight is 1: all for a kind without residual weighting (WR -9), else those
    with a residual under 2 ms."""
    r = read_res(run / "hypoDD.res")
    xyz = read_reloc(run / f"hypoDD.reloc.001.{n - 1:03d}")[["x", "y", "z"]]
    r["separation_start"] = np.linalg.norm(xyz.loc[r.id_1].to_numpy() - xyz.loc[r.id_2].to_numpy(), axis=1)
    cc = r.kind <= 2
    r["kind_name"] = r.kind.map(KINDS)
    r["ratio"] = r.weight / (r.qual * r.kind.map(dict(zip(KINDS, row[[1, 2, 5, 6]]))))
    r["u"] = r.separation_start / np.where(cc, row[4], row[8])
    weighted = np.where(cc, row[3], row[7]) >= 0
    return r[(r.qual > 0) & (~weighted | (r.residual_ms.abs() < 2.0))].reset_index(drop=True)


def taper(u, a, b):
    return np.clip(1 - u ** a, 0, None) ** b


report, rows, sweep, weights, per_event = {}, [], [], [], []
with tempfile.TemporaryDirectory() as tmp:
    for name, src in EXAMPLES.items():
        # seis, as the study ran it, before the original runs: the same result
        kw = seis_inputs(src)
        seis = seis_run(kw)
        study = pd.read_csv(OUT / f"{name}.csv", index_col="id")
        assert sorted(seis.index) == sorted(study.index), name
        for k in ("latitude", "longitude", "depth"):
            assert np.array_equal(seis.loc[study.index, k].to_numpy(), study[k].to_numpy()), (name, k)

        bundled = read_reloc(src / "hypoDD.reloc")
        text = (src / "hypoDD.inp").read_text()
        o1 = run_hypodd(src, tmp, f"{name}-cid1", text)
        o0 = run_hypodd(src, tmp, f"{name}-cid0", with_cid(text, 0))
        oracle1, oracle0 = read_reloc(o1 / "hypoDD.reloc"), read_reloc(o0 / "hypoDD.reloc")
        oracle = oracle0[oracle0.cid == 1]  # as scripts/01_compare.py keeps seis's cluster 1
        files = {}
        for f in ("hypoDD.reloc", "hypoDD.loc", "hypoDD.sta", "hypoDD.res"):
            files[f + ": CID 0 run, byte for byte as the CID 1 run"] = (o0 / f).read_bytes() == (o1 / f).read_bytes()
        la, lb = (pd.read_csv(d / "hypoDD.loc", sep=r"\s+", header=None).to_numpy(float) for d in (o1, src))
        files["hypoDD.loc: values that differ from the bundled file (magnitude to its one decimal)"] = int(
            (la[:, [i for i in range(la.shape[1]) if i != 16]] != lb[:, [i for i in range(lb.shape[1]) if i != 16]]).sum()
            + (np.abs(la[:, 16] - lb[:, 16]) > 0.05 + 1e-9).sum())
        res1, res_b = read_res(o1 / "hypoDD.res"), read_res(src / "hypoDD.res")
        files["hypoDD.res: rows, as bundled"] = [len(res1), len(res_b)]
        # How far apart the cross-correlation pairs are after the last iteration (hypoDD.res offset)
        cc = res1[res1.kind <= 2]
        files["hypoDD.res: cross-correlation separation after the last iteration, median (m)"] = dict(
            distinct_pairs=float(cc.drop_duplicates(["id_1", "id_2"]).offset_m.median()), rows=float(cc.offset_m.median()))
        iterations = sorted(int(p.name.rsplit(".", 1)[1]) for p in o1.glob("hypoDD.reloc.001.*"))

        pairs = [("seis / original here (the oracle)", seis, oracle), ("seis / original's bundled file (the study)", seis, bundled),
                 ("original here / bundled file", oracle, bundled), ("original here, CID 0 / CID 1", oracle, oracle1)]
        # The isolating experiment: both programs with no distance cutoff in any set
        free = no_cutoffs(text)
        o_free = read_reloc(run_hypodd(src, tmp, f"{name}-no-cutoffs", free) / "hypoDD.reloc")
        s_free = seis_run(seis_inputs(src, free))
        pairs += [("seis / original, both without distance cutoffs (experiment)", s_free, o_free),
                  ("original without / with distance cutoffs (experiment)", o_free, oracle1)]
        if O0.is_file():  # the unoptimised build (optional)
            r0 = run_hypodd(src, tmp, f"{name}-O0", text, binary=O0)
            pairs.append(("original here, -O0 / -O3 build", read_reloc(r0 / "hypoDD.reloc"), oracle1))
            files["hypoDD.loc: -O0 build, byte for byte as the -O3 build"] = (r0 / "hypoDD.loc").read_bytes() == (o1 / "hypoDD.loc").read_bytes()
            files["hypoDD.reloc: -O0 build, events with the same printed location as the -O3 build"] = int(
                (read_reloc(r0 / "hypoDD.reloc")[["latitude", "longitude", "depth"]]
                 == oracle1[["latitude", "longitude", "depth"]]).all(axis=1).sum())
        for key, a, b in pairs:
            metrics, error = study_metrics(a, b)
            if "CID" not in key and "-O0" not in key and not key.startswith("original without"):
                per_event.append(pd.DataFrame(dict(example=name, pair=key, id=b.index.intersection(a.index), relative_m=error)))
            rows.append(dict(example=name, pair=key, **metrics, **{f"tests_{k}": v for k, v in location_stats(b, a).items()}))
        porting = {"location": location_stats(oracle, seis), "columns": column_stats(oracle, seis),
                   "events_relocated": dict(oracle=len(oracle), seis=len(seis))}

        # The first iterations (seis's tests: iterations 1-4 of example 1, iteration 1 of example 2)
        firsts = []
        for n in (range(1, 5) if name == "Hayward" else [1]):
            it = read_reloc(o1 / f"hypoDD.reloc.001.{n:03d}")
            firsts.append(dict(iteration=n, **location_stats(it, seis_run(kw, n))))
        porting["first_iterations"] = firsts
        if F64.is_file():
            # One iteration with both builds: positions against seis's, and the residuals of
            # hypoDD.res of one build against the other's (row for row)
            one = {b: run_hypodd(src, tmp, f"{name}-one-{b}", cut(with_cid(text, 0), 1), binary=binary)
                   for b, binary in (("single", BIN), ("double", F64))}
            s1 = seis_run(kw, 1)
            ra, rb = (read_res(one[b] / "hypoDD.res") for b in ("single", "double"))
            assert (ra[["station", "id_1", "id_2", "kind"]].to_numpy() == rb[["station", "id_1", "id_2", "kind"]].to_numpy()).all()
            d = (ra.residual_ms - rb.residual_ms).abs()
            porting["double_precision_build, one iteration"] = {
                "positions against seis, -O3 build": location_stats(read_reloc(one["single"] / "hypoDD.reloc"), s1),
                "positions against seis, -fdefault-real-8 build": location_stats(read_reloc(one["double"] / "hypoDD.reloc"), s1),
                "residuals, one build against the other (ms)": dict(rows=len(d), median=float(d.median()), max=float(d.max()))}
        if name == "Hayward":
            ratios = error_ratios(oracle, seis)
            porting["error_ratios_final"] = dict(count=len(ratios), min=float(ratios.min()), max=float(ratios.max()),
                                                 median=float(np.median(ratios)))
            # one iteration (the first set only): the error scale
            one = run_hypodd(src, tmp, "Hayward-one", cut(with_cid(text, 0), 1))
            r1 = error_ratios(read_reloc(one / "hypoDD.reloc"), seis_run(kw, 1), minimum=5.0)
            porting["error_ratios_one_iteration"] = dict(count=len(r1), median=float(r1[len(r1) // 2]),
                                                         largest_deviation=float(np.abs(r1 - 1).max()))
        else:
            for n in SWEEP:
                it = read_reloc(o1 / f"hypoDD.reloc.001.{n:03d}")
                s = seis_run(kw, n)
                k, slope, dz = centred_depths(s, it)
                sweep.append(dict(iteration=n, events=k, slope=slope, median_abs_dz_m=dz,
                                  **{f"tests_{a}": b for a, b in location_stats(it, s).items()}))
            # The weights of iteration 12 (set 3: no residual weighting of the cross-correlation
            # data) and of the last iteration: hypoDD.res against the separations at the start
            o12 = run_hypodd(src, tmp, "Calaveras-12", cut(text, 12))
            sets12, last = cut_sets(kw["iterations"], 12)[-1], kw["iterations"][-1]
            ro = weight_table(o12, 12, sets12)
            rs = seis_residuals(kw, 12)
            rs["kind_name"] = rs.kind.map(KINDS)
            rs["seis_ratio"] = rs.weight / (rs.weight_apriori * rs.kind.map(dict(zip(KINDS, sets12[[1, 2, 5, 6]]))))
            key = ["id_1", "id_2", "station", "kind"]
            ro, rs = (t.sort_values(key + ["dt"]).reset_index(drop=True) for t in (ro, rs))
            for t in (ro, rs):
                t["occurrence"] = t.groupby(key).cumcount()
            m = ro.merge(rs[key + ["occurrence", "weight", "seis_ratio", "separation"]], on=key + ["occurrence"],
                         suffixes=("_oracle", "_seis"), validate="1:1")
            weights = [m.assign(run="iteration 12")]
            final = weight_table(o1, iterations[-1], last).assign(run=f"iteration {iterations[-1]} (last)")
            weights.append(final)
            report["Calaveras_iteration_12_rows"] = dict(oracle_kept=len(ro), seis=len(rs), matched=len(m))
        report[name] = dict(files=files, iterations_written=[iterations[0], iterations[-1]], porting=porting)
        shutil.copy(o1 / "hypoDD.log", OUT / f"oracle_{name}_hypoDD.log")  # kept with the run (not committed)

comparison = pd.DataFrame(rows)
comparison.to_csv(OUT / "oracle_comparison.csv", index=False)
pd.DataFrame(sweep).to_csv(OUT / "oracle_iterations.csv", index=False)
pd.concat(per_event).round(3).to_csv(OUT / "oracle_events.csv", index=False)  # centred 3D differences, m
w = pd.concat(weights, ignore_index=True)
w["taper_5_5"], w["taper_3_3"] = taper(w.u, 5, 5), taper(w.u, 3, 3)
# Committed summary: per run, kind and bin of u (0.05 wide), the original's ratio and seis's
w["bin"] = pd.cut(w.u, np.linspace(0, 1, 21))
wsum = (w.groupby(["run", "kind_name", "bin"], observed=True)
        .agg(rows=("ratio", "size"), u_median=("u", "median"), ratio_median=("ratio", "median"),
             ratio_min=("ratio", "min"), ratio_max=("ratio", "max"), seis_ratio_median=("seis_ratio", "median"),
             taper_5_5_median=("taper_5_5", "median"), taper_3_3_median=("taper_3_3", "median")).reset_index())
wsum["bin"] = wsum["bin"].astype(str)
wsum.to_csv(OUT / "oracle_weights.csv", index=False)

fits = {}
for (run, kind), g in w[(w.u > 0.1) & (w.u < 0.95)].groupby(["run", "kind_name"]):
    f = {f"({a}, {b})": float(np.median(np.abs(g.ratio / taper(g.u, a, b) - 1))) for a, b in ((5, 5), (3, 3), (2, 2))}
    best = (5, 5) if kind.startswith("cc") else (3, 3)
    dev = np.abs(g.ratio / taper(g.u, *best) - 1)
    fits[f"{run}, {kind}"] = f | {"none": float(np.median(np.abs(g.ratio - 1))), "rows": len(g),
                                  f"largest deviation from {best}": float(dev.max()),
                                  "rows within 0.1 % of it": int((dev < 1e-3).sum())}
    # and both exponents fitted freely (least squares of the ratio on (1 - u^a)^b, from a = b = 1)
    (a, b), _ = curve_fit(taper, g.u.to_numpy(), g.ratio.to_numpy(), p0=(1.0, 1.0), bounds=([0.1, 0.1], [50, 50]))
    fits[f"{run}, {kind}"] |= {"free fit: a": float(a), "free fit: b": float(b),
                               "free fit: median |ratio / taper - 1|": float(np.median(np.abs(g.ratio / taper(g.u, a, b) - 1)))}
    if run == "iteration 12":
        fits[f"{run}, {kind}"] |= {"seis: median ratio": float(g.seis_ratio.median()),
                                   "seis: largest |ratio - 1|": float(np.abs(g.seis_ratio - 1).max())}
report["weight taper fits (u = separation at the start over the cutoff, 0.1 to 0.95: median |ratio / taper - 1|)"] = fits

# Tolerances and verdicts: every criterion of seis's oracle tests of the two examples
P = {k: report[k]["porting"] for k in EXAMPLES}
h, c = P["Hayward"]["location"], P["Hayward"]["columns"]
crit = [
    ("Example 1 SVD: RMS horizontal", "< 2.8 m", h["rms_h_m"], h["rms_h_m"] < 2.8),
    ("Example 1 SVD: RMS depth", "< 5.2 m", h["rms_z_m"], h["rms_z_m"] < 5.2),
    ("Example 1 SVD: largest horizontal", "< 4.6 m", h["max_h_m"], h["max_h_m"] < 4.6),
    ("Example 1 SVD: largest depth", "< 14.3 m", h["max_z_m"], h["max_z_m"] < 14.3),
    ("Example 1 SVD: origin times beyond half the print resolution", "< 6.5 ms", c["time_beyond_half_resolution_s"] * 1e3,
     c["time_beyond_half_resolution_s"] < 6.5e-3),
    ("Example 1 SVD: used-observation counts (relative)", "< 5 %", c["counts_relative"] * 100, c["counts_relative"] < 0.05),
    ("Example 1 SVD: RMS columns", "< 2.05 ms", c["rms_s"] * 1e3, c["rms_s"] < 2.05e-3),
    ("Example 1 SVD: error ratios, all 48", "0.979 to 1.205",
     f"{P['Hayward']['error_ratios_final']['min']:.3f} to {P['Hayward']['error_ratios_final']['max']:.3f}",
     P["Hayward"]["error_ratios_final"]["count"] == 48 and 0.979 <= P["Hayward"]["error_ratios_final"]["min"]
     and P["Hayward"]["error_ratios_final"]["max"] < 1.205),
    ("Example 1, one iteration: median error ratio", "within 0.00036 of 1",
     P["Hayward"]["error_ratios_one_iteration"]["median"],
     abs(P["Hayward"]["error_ratios_one_iteration"]["median"] - 1) < 0.00036),
    ("Example 1, one iteration: every error ratio", "within 0.0026 of 1",
     P["Hayward"]["error_ratios_one_iteration"]["largest_deviation"],
     P["Hayward"]["error_ratios_one_iteration"]["largest_deviation"] < 0.0026),
    *[(f"Example 1, iteration {f['iteration']}: RMS horizontal / depth", "< 0.72 / 1.22 m",
       f"{f['rms_h_m']:.2f} / {f['rms_z_m']:.2f}", f["rms_h_m"] < 0.72 and f["rms_z_m"] < 1.22)
      for f in P["Hayward"]["first_iterations"]],
    ("Example 2 LSQR: median horizontal", "< 14.7 m", P["Calaveras"]["location"]["median_h_m"],
     P["Calaveras"]["location"]["median_h_m"] < 14.7),
    ("Example 2 LSQR: median depth", "< 61.1 m", P["Calaveras"]["location"]["median_z_m"],
     P["Calaveras"]["location"]["median_z_m"] < 61.1),
    ("Example 2, iteration 1: RMS horizontal / depth", "< 0.35 / 0.62 m",
     f"{P['Calaveras']['first_iterations'][0]['rms_h_m']:.2f} / {P['Calaveras']['first_iterations'][0]['rms_z_m']:.2f}",
     P["Calaveras"]["first_iterations"][0]["rms_h_m"] < 0.35 and P["Calaveras"]["first_iterations"][0]["rms_z_m"] < 0.62),
]
report["tolerances"] = [dict(criterion=a, tolerance=b, observed=v, met=bool(ok)) for a, b, v, ok in crit]
# seis's test caps on example 2 were set at 1.3 times this very difference, so they cannot detect
# it. The criterion that can: the centred depths on a 1:1 slope within 1 %, about 30 times the
# original's own departure from its bundled files (0.0003 and 0.0002).
for t in report["tolerances"]:
    if t["criterion"].startswith("Example 2 LSQR"):
        t["note"] = "seis's cap, set at 1.3 times this difference: it cannot detect it"
slopes = comparison.set_index(["example", "pair"]).depth_slope
ORACLE, NO_CUTOFFS = "seis / original here (the oracle)", "seis / original, both without distance cutoffs (experiment)"
for name, label in (("Hayward", "Example 1"), ("Calaveras", "Example 2")):
    for pair, what in ((ORACLE, ""), (NO_CUTOFFS, ", both without distance cutoffs (experiment)")):
        v = float(slopes[name, pair])
        report["tolerances"].append(dict(
            criterion=f"{label}{what}: centred depth slope, seis on the original",
            tolerance="within 0.01 of 1 (the original on its bundled file: "
                      f"{float(slopes[name, 'original here / bundled file']):.4f})", observed=v, met=abs(v - 1) <= 0.01))
# The verdict (CONTRIBUTING.md, "Oracles"). A seis defect needs: a criterion missed with the
# distance cutoffs, every criterion met without them (in both programs), and the weights of
# iteration 12 showing the original's taper, (1 - u^5)^5 for cross-correlation and (1 - u^3)^3
# for catalog data, fitted freely within 0.05 in both exponents, where seis's are not tapered.
met = {t["criterion"]: t["met"] for t in report["tolerances"]}
missed = [k for k, v in met.items() if not v and "experiment" not in k]
experiment = all(v for k, v in met.items() if "experiment" in k)
taper_shown = all(
    abs(fits[f"iteration 12, {kind}"]["free fit: a"] - e) < 0.05 and abs(fits[f"iteration 12, {kind}"]["free fit: b"] - e) < 0.05
    and fits[f"iteration 12, {kind}"]["seis: largest |ratio - 1|"] < 0.02
    for kind, e in (("cc P", 5), ("cc S", 5), ("ct P", 3)))
report["verdicts"] = {"hypoDD": "agrees within tolerance" if not missed else "differs: seis defect"
                      if experiment and taper_shown else "differs: not explained"}
save("oracle_hypodd", report)
print(comparison.to_string())
print(json.dumps(report["tolerances"], indent=1))
print(json.dumps(fits, indent=1))
