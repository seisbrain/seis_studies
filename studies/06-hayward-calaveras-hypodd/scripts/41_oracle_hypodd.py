# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the relocations: the original hypoDD on both examples, compared with seis.

hypoDD (HypoDD 2.1b, from SEIS_BIN_DIR, run as a black box: seis's HypoDD is clean room, and
the original's source is never read) runs in a copy of each example's dt.cc, dt.ct, event.sel
and station.sel, with the example's hypoDD.inp (cluster 1, CID 1) and with a copy that asks
for every cluster (CID 0), as seis relocates them (scripts/01_compare.py then keeps cluster 1).
seis's relocations are recomputed as scripts/01_compare.py computes them and must reproduce
results/<example>.csv.

Then every criterion of seis's own oracle tests of these examples (crates/seis-hypodd/tests/
oracle.rs, PORTING.md "Differential results and tolerances") is evaluated, and one more: the
centred depths of each example keep a 1:1 slope on the original's.
"""

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import seis.locate.hypodd as hdd

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
EXAMPLES = {"Hayward": STUDY / "data/hypodd/example1", "Calaveras": STUDY / "data/hypodd/example2"}
INPUTS = ("dt.cc", "dt.ct", "event.sel", "station.sel")
BIN = Path(os.environ.get("SEIS_BIN_DIR", "")) / "hypoDD"
# Optional: the same program built without optimisation (-O0; REPRODUCE.md), to check that the
# results do not depend on the build's -O3.
O0 = Path(os.environ.get("HYPODD_O0_BIN_DIR", "/nonexistent")) / "hypoDD"
if not BIN.is_file():
    raise SystemExit("set SEIS_BIN_DIR to the reference programs with hypoDD (seis's scripts/build_reference.sh with SEIS_HYPODD=ON)")
M_PER_DEG = 111_195.0  # as seis's oracle tests (crates/seis-hypodd/tests/oracle.rs)
# seis's horizontal uncertainties are the semi-axes of the 95 % ellipse (2.4477 standard errors);
# hypoDD prints 95 % intervals of one coordinate (1.96 standard errors), as seis's for depth.
ELLIPSE = 2.447746830680816 / 1.959963984540054
RELOC = "id lat lon depth x y z ex ey ez yr mo dy hr mi sc mag nccp nccs nctp ncts rcc rct cid".split()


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
def cut_schedule(schedule, n):
    """The first n iterations of the sets of iterations."""
    before = schedule.n_iterations.cumsum() - schedule.n_iterations
    left = (n - before).clip(lower=0)
    return schedule.assign(n_iterations=np.minimum(schedule.n_iterations, left)).query("n_iterations > 0")


COMMENT = re.compile(r"HypoDD cluster \d+; (?P<n_cc_p>\d+) P and (?P<n_cc_s>\d+) S cross-correlation, "
                     r"(?P<n_ct_p>\d+) P and (?P<n_ct_s>\d+) S catalog differential times; "
                     r"rms cc (?P<rms_cc>[\d.]+) s; rms ct (?P<rms_ct>[\d.]+) s")


def seis_run(kw, n=None):
    """seis's relocation (cluster 1, relocated events), its iteration sets cut to n. The numbers
    of times and the RMS residuals of an event are in the comment of its new origin."""
    if n is not None:
        kw = {**kw, "schedule": cut_schedule(kw["schedule"], n)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        catalog = hdd.relocate(**kw).catalog
    a = catalog.origins.query("preferred and cluster == 1").set_index("event_id")
    a.index = a.index.astype(int)
    return a.join(a.comments.str[0].str.extract(COMMENT).astype(float))


# --- Comparisons -----------------------------------------------------------------------------
def offsets(a, b):
    """East, north and depth differences in m on a common local tangent plane, as
    scripts/01_compare.py computes them (b is the reference)."""
    scale = 111190
    return np.column_stack([(a.longitude - b.longitude) * scale * np.cos(np.radians(b.latitude.mean())),
                            (a.latitude - b.latitude) * scale, a.depth - b.depth])


def study_metrics(a, b):
    """The study's numbers (scripts/01_compare.py), and the slope of the centred depths, for a against b."""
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
    of the larger (90: east), of the 95 % ellipse (ELLIPSE)."""
    ids = oracle.index.intersection(seis.index)
    o, s = oracle.loc[ids], seis.loc[ids]
    east_max = s.azimuth_max_horizontal_uncertainty == 90
    ex = np.where(east_max, s.max_horizontal_uncertainty, s.min_horizontal_uncertainty)
    ey = np.where(east_max, s.min_horizontal_uncertainty, s.max_horizontal_uncertainty)
    r = np.concatenate([o.ex / ex * ELLIPSE, o.ey / ey * ELLIPSE, o.ez / s.depth_uncertainty])
    keep = np.concatenate([o.ex, o.ey, o.ez]) >= minimum
    return np.sort(r[keep])


report, rows, per_event = {}, [], []
with tempfile.TemporaryDirectory() as tmp:
    for name, src in EXAMPLES.items():
        # seis, as the study ran it, before the original runs: the same result
        kw = hdd.io.read_inputs(src / "hypoDD.inp")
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
        if O0.is_file():  # the unoptimised build (optional)
            r0 = run_hypodd(src, tmp, f"{name}-O0", text, binary=O0)
            pairs.append(("original here, -O0 / -O3 build", read_reloc(r0 / "hypoDD.reloc"), oracle1))
            files["hypoDD.loc: -O0 build, byte for byte as the -O3 build"] = (r0 / "hypoDD.loc").read_bytes() == (o1 / "hypoDD.loc").read_bytes()
            files["hypoDD.reloc: -O0 build, events with the same printed location as the -O3 build"] = int(
                (read_reloc(r0 / "hypoDD.reloc")[["latitude", "longitude", "depth"]]
                 == oracle1[["latitude", "longitude", "depth"]]).all(axis=1).sum())
        for key, a, b in pairs:
            metrics, error = study_metrics(a, b)
            if "CID" not in key and "-O0" not in key:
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
        if name == "Hayward":
            ratios = error_ratios(oracle, seis)
            porting["error_ratios_final"] = dict(count=len(ratios), min=float(ratios.min()), max=float(ratios.max()),
                                                 median=float(np.median(ratios)))
            # one iteration (the first set only): the error scale
            one = run_hypodd(src, tmp, "Hayward-one", cut(with_cid(text, 0), 1))
            r1 = error_ratios(read_reloc(one / "hypoDD.reloc"), seis_run(kw, 1), minimum=5.0)
            porting["error_ratios_one_iteration"] = dict(count=len(r1), median=float(r1[len(r1) // 2]),
                                                         largest_deviation=float(np.abs(r1 - 1).max()))
        report[name] = dict(files=files, iterations_written=[iterations[0], iterations[-1]], porting=porting)
        shutil.copy(o1 / "hypoDD.log", OUT / f"oracle_{name}_hypoDD.log")  # kept with the run (not committed)

comparison = pd.DataFrame(rows)
comparison.to_csv(OUT / "oracle_comparison.csv", index=False)
pd.concat(per_event).round(3).to_csv(OUT / "oracle_events.csv", index=False)  # centred 3D differences, m

# Tolerances and verdicts: every criterion of seis's oracle tests of the two examples
P = {k: report[k]["porting"] for k in EXAMPLES}
h, c = P["Hayward"]["location"], P["Hayward"]["columns"]
crit = [
    ("Example 1 SVD: RMS horizontal", "< 0.41 m", h["rms_h_m"], h["rms_h_m"] < 0.41),
    ("Example 1 SVD: RMS depth", "< 1.4 m", h["rms_z_m"], h["rms_z_m"] < 1.4),
    ("Example 1 SVD: largest horizontal", "< 0.69 m", h["max_h_m"], h["max_h_m"] < 0.69),
    ("Example 1 SVD: largest depth", "< 2.05 m", h["max_z_m"], h["max_z_m"] < 2.05),
    ("Example 1 SVD: origin times beyond half the print resolution", "< 6.5 ms", c["time_beyond_half_resolution_s"] * 1e3,
     c["time_beyond_half_resolution_s"] < 6.5e-3),
    ("Example 1 SVD: used-observation counts (relative)", "< 3.3 %", c["counts_relative"] * 100, c["counts_relative"] < 0.033),
    ("Example 1 SVD: RMS columns", "< 2.05 ms", c["rms_s"] * 1e3, c["rms_s"] < 2.05e-3),
    ("Example 1 SVD: error ratios, all 48", "0.9798 to 1.0143",
     f"{P['Hayward']['error_ratios_final']['min']:.4f} to {P['Hayward']['error_ratios_final']['max']:.4f}",
     P["Hayward"]["error_ratios_final"]["count"] == 48 and 0.9798 <= P["Hayward"]["error_ratios_final"]["min"]
     and P["Hayward"]["error_ratios_final"]["max"] < 1.0143),
    ("Example 1, one iteration: median error ratio", "within 0.00037 of 1",
     P["Hayward"]["error_ratios_one_iteration"]["median"],
     abs(P["Hayward"]["error_ratios_one_iteration"]["median"] - 1) < 0.00037),
    ("Example 1, one iteration: every error ratio", "within 0.00185 of 1",
     P["Hayward"]["error_ratios_one_iteration"]["largest_deviation"],
     P["Hayward"]["error_ratios_one_iteration"]["largest_deviation"] < 0.00185),
    *[(f"Example 1, iteration {f['iteration']}: RMS horizontal / depth", "< 0.54 / 0.68 m",
       f"{f['rms_h_m']:.2f} / {f['rms_z_m']:.2f}", f["rms_h_m"] < 0.54 and f["rms_z_m"] < 0.68)
      for f in P["Hayward"]["first_iterations"]],
    *[(f"Example 2 LSQR: {what}", f"< {limit} m", P["Calaveras"]["location"][k], P["Calaveras"]["location"][k] < limit)
      for what, k, limit in (("median horizontal", "median_h_m", 0.46), ("median depth", "median_z_m", 3.05),
                             ("RMS horizontal", "rms_h_m", 1.0), ("RMS depth", "rms_z_m", 7.8),
                             ("largest horizontal", "max_h_m", 6.4), ("largest depth", "max_z_m", 64.0))],
    ("Example 2, iteration 1: RMS horizontal / depth", "< 0.35 / 0.62 m",
     f"{P['Calaveras']['first_iterations'][0]['rms_h_m']:.2f} / {P['Calaveras']['first_iterations'][0]['rms_z_m']:.2f}",
     P["Calaveras"]["first_iterations"][0]["rms_h_m"] < 0.35 and P["Calaveras"]["first_iterations"][0]["rms_z_m"] < 0.62),
]
report["tolerances"] = [dict(criterion=a, tolerance=b, observed=v, met=bool(ok)) for a, b, v, ok in crit]
# and the centred depths on a 1:1 slope within 1 %, about 30 times the original's own departure from
# its bundled files
slopes = comparison.set_index(["example", "pair"]).depth_slope
for name, label in (("Hayward", "Example 1"), ("Calaveras", "Example 2")):
    v = float(slopes[name, "seis / original here (the oracle)"])
    report["tolerances"].append(dict(
        criterion=f"{label}: centred depth slope, seis on the original",
        tolerance="within 0.01 of 1 (the original on its bundled file: "
                  f"{float(slopes[name, 'original here / bundled file']):.4f})", observed=v, met=abs(v - 1) <= 0.01))
report["verdicts"] = {"hypoDD": "agrees within tolerance" if all(t["met"] for t in report["tolerances"])
                      else "differs: not explained"}
save("oracle_hypodd", report)
print(comparison.to_string())
print(json.dumps(report["tolerances"], indent=1))
