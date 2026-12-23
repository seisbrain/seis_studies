# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: the original GrowClust on its own example, compared with seis.

growclust (the original Fortran 90, from SEIS_BIN_DIR: seis's scripts/build_reference.sh builds
it from the vendored sources) runs `ssprings.inp` in a copy of the example folder: the inputs
seis read. seis's catalog is recomputed as scripts/01_relocate.py computes it. Two experiments
isolate the causes that seis's GrowClust notes give for the differences (crates/seis-growclust/
PORTING.md, deviations 1 and 2): seis given the original's rounded interpolated model
(TT/vzfine.txt), and the original built with every real in double precision
(scripts/40_build_growclust_f64.sh).
"""

from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import seis.io as sio
import seis.locate.growclust as grow

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
base = STUDY / "data/growclust/GrowClust/EXAMPLE"
files = base / "IN"
BIN = Path(os.environ.get("SEIS_BIN_DIR", "")) / "growclust"
F64 = STUDY / "build/growclust_f64/growclust_f64"
if not BIN.is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (growclust): seis's scripts/build_reference.sh")
if not F64.is_file():
    raise SystemExit("build the double-precision experiment first: scripts/40_build_growclust_f64.sh")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=float) + "\n")


# --- seis, as scripts/01_relocate.py runs it, and with the original's rounded model -----------
events = grow.io.read_evlist_inputs(files / "evlist.txt", fmt=1)
stations = grow.io.read_stlist_inputs(files / "stlist.txt", fmt=1)
dt = grow.io.read_xcordat_inputs(files / "xcordata.txt", tdif_fmt=12)
settings = dict(vp_vs_ratio=1.732, min_ray_parameter=0, min_depth=0, max_depth=26000, depth_spacing=1000,
                min_distance=0, max_distance=200000, distance_spacing=2000, min_cc=0.6, max_pair_station_distance=80000,
                max_rms=0.2, min_pair_cc=0, min_cc_keep=0, min_good=0, p_only=False, n_bootstrap=0)


def seis_run(model_file):
    model = sio.read_velocity_model(model_file, format="growclust.vzmodel", datum=0, vp_vs_ratio=1.732)
    return grow.relocate_tables(events, stations, model, differential_times=dt, **settings).set_index("event_id")


# --- The original, and its double-precision build, in copies of the example folder ------------
def original(program, tmp):
    run = Path(tmp) / program.name
    shutil.copytree(base, run)
    for path in [run, *run.rglob("*")]:  # the copy may keep read-only modes
        path.chmod(path.stat().st_mode | 0o200)
    for d in ("OUT", "TT"):  # the bundled outputs are kept apart: the program writes its own
        shutil.rmtree(run / d)
        (run / d).mkdir()
    proc = subprocess.run([str(program), "ssprings.inp"], cwd=run, capture_output=True, text=True, timeout=3600)
    if proc.returncode or not (run / "OUT/out.growclust_cat").stat().st_size:
        raise RuntimeError(f"{program.name} failed: {proc.stderr[-500:]}")
    return run


def table(path):
    """A travel-time table: a header line, the node counts, the depth axis, then one row per distance
    (the distance and a time per depth)."""
    lines = path.read_text().splitlines()
    n_dist, n_dep = map(int, lines[1].split())
    depths = np.array(lines[2].split(), float)
    rows = np.array([s.split() for s in lines[3:3 + n_dist]], float)
    assert depths.shape == (n_dep,) and rows.shape == (n_dist, n_dep + 1) and not "".join(lines[3 + n_dist:]).strip()
    return dict(depths=depths, distances=rows[:, 0], times=rows[:, 1:])


with tempfile.TemporaryDirectory() as tmp:
    o1, o2 = original(BIN, tmp), original(F64, tmp)
    same = {f: (o1 / f).read_bytes() == (base / f).read_bytes()
            for f in ("OUT/out.growclust_cat", "OUT/out.growclust_clust", "TT/vzfine.txt", "TT/tt.pg", "TT/tt.sg")}
    log = lambda d: (d / "OUT/out.growclust_log").read_text().split("Run Summary")[-1]  # noqa: E731
    same["OUT/out.growclust_log (run summary)"] = log(o1) == log(base)
    tables = {}
    for f in ("TT/tt.pg", "TT/tt.sg"):  # printed with four decimals
        tx, ty = (table(d / f) for d in (o1, base))
        assert all(np.array_equal(tx[k], ty[k]) for k in ("depths", "distances")), f
        x, y = tx["times"], ty["times"]
        tables[f] = dict(depths=len(tx["depths"]), distances=len(tx["distances"]), times=x.size,
                         same_axes=True, differing_times=int((x != y).sum()),
                         largest_difference_s=np.abs(x - y).max())
    shutil.copy(o1 / "TT/vzfine.txt", OUT / "oracle_vzfine.txt")  # kept with the run (not committed)
    sols = {"original": grow.io.read_catalog(o1 / "OUT/out.growclust_cat").set_index("event_id"),
            "original_f64": grow.io.read_catalog(o2 / "OUT/out.growclust_cat").set_index("event_id"),
            "seis": seis_run(files / "vzmodel.txt"),
            "seis_rounded_model": seis_run(o1 / "TT/vzfine.txt")}

study = pd.read_csv(OUT / "membership.csv", index_col=0)
study.index = study.index.astype(sols["seis"].index.dtype)
for k in ("latitude", "longitude", "depth", "cluster"):  # the same seis, the same result
    assert np.array_equal(sols["seis"].loc[study.index, k].to_numpy(), study[k].to_numpy()), k


def offsets(a, b):
    """East, north and depth differences on a common local tangent plane, in m (as 01_relocate.py)."""
    scale = 111190
    return np.column_stack([(a.longitude - b.longitude) * scale * np.cos(np.radians(b.latitude.mean())),
                            (a.latitude - b.latitude) * scale, a.depth - b.depth])


def clusters(table):
    return sorted([set(g.index) for _, g in table.groupby("cluster") if len(g) >= 2], key=len, reverse=True)


pairs = {  # key: (label, seis or original, compared with)
    "study": ("seis / original", "seis", "original"),
    "rounded": ("seis with the rounded model / original", "seis_rounded_model", "original"),
    "f64": ("seis / double-precision original", "seis", "original_f64"),
    "both": ("seis with the rounded model / double-precision original", "seis_rounded_model", "original_f64"),
    "original": ("double-precision original / original", "original_f64", "original")}
WORST = sols["seis"].index.dtype.type(1043388)  # the study's largest vertical difference
rows, cdf = [], []
for key, (label, x, y) in pairs.items():
    a, b = sols[x], sols[y].loc[sols[x].index]
    ca, cb = clusters(a), clusters(b)
    common = sorted(ca[0] & cb[0])
    delta = offsets(a.loc[common], b.loc[common])
    centred = delta - delta.mean(axis=0)
    h, v = np.hypot(*centred[:, :2].T), np.abs(centred[:, 2])
    raw = offsets(a, b)
    # the position printed as the catalog prints it (1e-5 degrees, 1 m) equals the other's
    printed = pd.Series(np.isclose(a.latitude.round(5), b.latitude.round(5), rtol=0, atol=1e-9)
               & np.isclose(a.longitude.round(5), b.longitude.round(5), rtol=0, atol=1e-9)
               & np.isclose((a.depth / 1000).round(3), (b.depth / 1000).round(3), rtol=0, atol=1e-9), index=a.index)
    only = set().union(*ca) ^ set().union(*cb)  # relocated (in a cluster of two or more) by one only
    rows.append(dict(key=key, pair=label, events=len(a), relocated=sum(map(len, ca)), relocated_other=sum(map(len, cb)),
                     same_clusters=sum(c in cb for c in ca), clusters=len(ca), main_common=len(common),
                     same_cluster_numbers=int((a.cluster == b.cluster).sum()),
                     same_printed_position=int(printed.sum()),
                     same_printed_position_relocated=int(printed[sorted(set().union(*ca) & set().union(*cb))].sum()),
                     relocated_by_one_only=" ".join(map(str, sorted(only))),
                     largest_horizontal_m=np.hypot(*raw[:, :2].T).max(), largest_vertical_m=np.abs(raw[:, 2]).max(),
                     largest_vertical_relative=(np.abs(raw[:, 2]) / b.depth.abs()).max(),  # of the second's depth
                     main_p90_horizontal_m=np.quantile(h, .9), main_p90_vertical_m=np.quantile(v, .9),
                     main_within_50m_horizontal=(h <= 50).mean(), main_within_100m_vertical=(v <= 100).mean(),
                     main_largest_vertical_m=v.max(), main_largest_vertical_event=np.array(common)[v.argmax()],
                     depth_1043388_m=a.loc[WORST, "depth"], depth_1043388_other_m=b.loc[WORST, "depth"]))
    # the distributions (each column sorted on its own), to the centimetre: the figure's data
    cdf.append(pd.DataFrame(dict(pair=key, horizontal=np.sort(h).round(2), vertical=np.sort(v).round(2))))
pd.DataFrame(rows).to_csv(OUT / "oracle_comparison.csv", index=False)
pd.concat(cdf).to_csv(OUT / "oracle_main_cluster.csv", index=False)
# The tolerance: the catalog's printed precision (1e-5 degree, 1 m), once both documented deviations are
# removed; with either left in, the differences are the deviations' (PORTING.md, deviations 1 and 2).
table_rows = pd.DataFrame(rows).set_index("key")
tolerances = {}
for key in pairs:
    r = table_rows.loc[key]
    tolerances[key] = {
        "same printed position (1e-5 degree, 1 m)": dict(tolerance=f"all {r.events}",
                                                         observed=int(r.same_printed_position),
                                                         met=bool(r.same_printed_position == r.events)),
        "same clusters of two or more": dict(tolerance=f"all {r.clusters}", observed=int(r.same_clusters),
                                             met=bool(r.same_clusters == r.clusters))}
save("oracle_outputs", dict(bundled_outputs_reproduced=same, bundled_tables=tables, tolerances=tolerances,
                            compiler_f64=(STUDY / "build/growclust_f64/compiler.txt").read_text().strip(),
                            flags_f64=(STUDY / "build/growclust_f64/flags.txt").read_text().strip()))
