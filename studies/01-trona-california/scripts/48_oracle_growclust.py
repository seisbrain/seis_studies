# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the GrowClust relocation: the original GrowClust on the events, stations, model and
differential times of scripts/15_relocate.py (7.8 million catalog times and 103 thousand correlation
delays, min_cc 0.68, 30 bootstrap resamples).

The wrapper of seis's own oracle tests (seis.test.reference.growclust) writes the input files from the
same objects. At the study's commit it rounds the positions, the elevations, the model, the times and the
coefficients; here its writer runs with those formats changed, in memory, to give them in full, as seis uses
them and as seis's main writes them since seis#55. Rounding matters: positions to 1e-6 degrees moved two
times of one event pair across the 80 km limit, which changed the order of the mergers.

- The original against seis as the study ran it: relocated events, positions and clusters, with the
  events of seis's largest cluster and the others apart.
- The original GrowClust against the original hypoDD (results/oracle_hypodd_events.csv, so this runs after
  scripts/45_oracle_hypodd.py), as the section compares seis's two relocators.
- What the differences come from: seis on the original's fine model, which the original rounds to the
  digits of vzfine.txt (seis's deviation 2), and the original with every real in double precision
  (scripts/47_build_growclust_f64.sh; seis's deviation 1), compared with that run of seis.
The bootstrap uncertainties are not compared: the 30 resamples are drawn at random by different
generators, and the original would need 31 such runs.

Writes results/oracle_growclust_events.csv and oracle_growclust.json.
"""

from pathlib import Path
import inspect
import json
import os
import sys
import tempfile
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.growclust as grow  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import to_obspy  # noqa: E402
from seis.core._relative import event_numbers  # noqa: E402
from seis.test.reference import growclust as ref_grow  # noqa: E402
from seis.test.reference.growclust import core as ref_grow_core  # noqa: E402
from common import OUT, STUDY, comcat_id, hk_model, inventory, load_tables, rotate, xy  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
F64 = STUDY / "build/growclust_f64/growclust_f64"
if not (BIN / "growclust").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (REPRODUCE.md)")
if not F64.is_file():
    raise SystemExit("build the double-precision experiment first: bash scripts/47_build_growclust_f64.sh")
warnings.simplefilter("ignore")


def strict(x):
    """NaN as null, numpy scalars as Python ones, for JSON."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    return x


# --- The differential times of scripts/15_relocate.py -------------------------------------------------
located, inv, model = load_tables("tables_hypo"), inventory(), hk_model()
summary = json.loads((OUT / "relocation_summary.json").read_text())
cc, null = pd.read_pickle(OUT / "dt_cc.pkl"), pd.read_pickle(OUT / "dt_cc_null.pkl")
threshold = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(threshold)].drop(columns=["lag", "n_components"], errors="ignore")
MIN_CC = round(min(threshold.values()), 2)
ct = pd.read_pickle(OUT / "dt_ct.pkl").assign(cc=MIN_CC)
key = ["event_id_1", "event_id_2", "network", "station", "phase"]
dup = ct.set_index(key).index.isin(good.set_index(key).index)
measured = good[ct.columns].copy()
for col in ct.select_dtypes("category"):
    dtype = pd.CategoricalDtype(ct[col].cat.categories.union(measured[col].unique()))
    ct[col] = ct[col].astype(dtype)
    measured[col] = measured[col].astype(dtype)
times = pd.concat([ct[~dup], measured], ignore_index=True)
counts = json.loads((OUT / "dt_counts.json").read_text())["growclust"]
assert (int((~dup).sum()), len(good)) == (counts["catalog"], counts["cc"])
del cc, null, good, ct, dup, measured

# --- seis, as it ran ---------------------------------------------------------------------------------
KEPT = ["latitude", "longitude", "depth", "relocated", "cluster", "cluster_size"]
study = pd.read_pickle(OUT / "growclust_table.pkl").set_index("event_id")  # with its 30 resamples
table = locate.events_table(located)
seconds = {}


def seis_run(velocity_model, **kw):
    t0 = time.time()
    out = grow.relocate_tables(table, inv, velocity_model, differential_times=times, min_cc=MIN_CC, seed=1, **kw)
    return out.set_index("event_id"), time.time() - t0


runs = {}
mine, seconds["seis, no bootstrap"] = seis_run(model)
pd.testing.assert_frame_equal(mine[KEPT], study[KEPT])
assert int(mine.relocated.sum()) == summary["growclust"]["n_relocated"]
assert int(mine.cluster_size.max()) == summary["growclust"]["largest_cluster"]
runs["seis"] = mine[KEPT]

# --- The original ------------------------------------------------------------------------------------
IN_FULL = {  # evlist.txt, stlist.txt and the datum from it, xcordata.txt, vzmodel.txt
    "{origin.latitude:.6f} {origin.longitude:.6f} {depth:.4f}": "{origin.latitude:.17g} {origin.longitude:.17g} {depth:.17g}",
    "{row.latitude:.6f} {row.longitude:.6f} {row.elevation:.1f}": "{row.latitude:.17g} {row.longitude:.17g} {row.elevation:.17g}",
    "elevations.append(round(row.elevation, 1))": "elevations.append(row.elevation)",
    "{row.dt:.5f}": "{row.dt:.17g}",
    "{row.rxcor:.4f}": "{row.rxcor:.17g}",
    "{d:.4f} {p:.4f} {s:.4f}": "{d:.17g} {p:.17g} {s:.17g}",
}
_source = inspect.getsource(ref_grow_core.write_inputs)
for _rounded, _full in IN_FULL.items():
    assert _source.count(_rounded) == 1, f"the wrapper's format {_rounded}"
    _source = _source.replace(_rounded, _full)
_namespace = dict(ref_grow_core.__dict__)
exec(compile(_source, "write_inputs_full_precision", "exec"), _namespace)
WRITTEN = {}


def write_inputs(workdir, *args):
    """The wrapper's writer with its numbers in full, once: every run reads the same files."""
    if "folder" not in WRITTEN:
        WRITTEN["folder"], WRITTEN["returned"] = workdir, _namespace["write_inputs"](workdir, *args)
    else:
        for f in ("evlist.txt", "stlist.txt", "xcordata.txt", "vzmodel.txt"):
            if not (Path(workdir) / f).exists():
                os.link(Path(WRITTEN["folder"]) / f, Path(workdir) / f)
    return WRITTEN["returned"]


ref_grow_core.write_inputs = write_inputs
objects = to_obspy(located)
by_number = {v: k for k, v in event_numbers(objects).items()}


def original(work, binary):
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary)
    t0 = time.time()
    try:
        # no seed: it would be given in a namelist, and the generators differ anyway
        ref_grow.relocate(objects, inv, model, differential_times=times, min_cc=MIN_CC, n_bootstrap=0, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    r = ref_grow_core.read_catalog(work / "out.growclust_cat")
    r = r[r.evid.isin(list(by_number))]
    size = r.n_branch.to_numpy()
    return pd.DataFrame(dict(
        latitude=r.latitude.to_numpy(), longitude=r.longitude.to_numpy(), depth=r.depth.to_numpy() * 1000,
        relocated=size > 1, cluster=r.cluster.to_numpy(), cluster_size=size),
        index=pd.Index(r.evid.map(by_number), name="event_id")), time.time() - t0


ORIGINAL, DOUBLE, ROUNDED = "original", "double-precision original", "seis on the original's rounded model"
with tempfile.TemporaryDirectory(dir=STUDY / "build") as tmp:  # 0.4 GB of times, not in a tmpfs
    tmp = Path(tmp)
    runs[ORIGINAL], seconds["original, no bootstrap, with writing its files"] = original(tmp / "gc", BIN)
    print(seconds, flush=True)
    # seis on the fine model as the original rounds it (depths from its datum, the mean elevation of its list)
    datum = float(pd.read_csv(tmp / "gc" / "stlist.txt", sep=r"\s+", header=None)[3].mean())
    vp_vs = float((model["vp"].values / model["vs"].values).mean())
    rounded = sio.read_velocity_model(tmp / "gc" / "vzfine.txt", format="growclust.vzmodel", datum=datum, vpvs_factor=vp_vs)
    runs[ROUNDED], seconds["seis on the original's rounded model"] = seis_run(rounded)
    runs[ROUNDED] = runs[ROUNDED][KEPT]
    (tmp / "f64").mkdir()
    (tmp / "f64" / "growclust").symlink_to(F64)
    runs[DOUBLE], seconds["double-precision original, no bootstrap"] = original(tmp / "gc64", tmp / "f64")
    print(seconds, flush=True)

# the events either program moves, as the page prints them; the input position of the others is the same
events = pd.concat(runs, names=["run", "event_id"])[KEPT].reset_index()
events["event_id"] = events.event_id.map(comcat_id)
events = events.round(dict(latitude=6, longitude=6, depth=1)).set_index(["event_id", "run"])[
    ["latitude", "longitude", "depth", "cluster_size"]].unstack("run")
events.columns = [f"{c} ({r})" for c, r in events.columns]
events.to_csv(OUT / "oracle_growclust_events.csv")


# --- Event by event, and the clusters ------------------------------------------------------------------
def pairwise(name, base):
    """Positions over all events (one not relocated keeps its input position), and how the clusters of
    two events or more compare."""
    a, b = runs[name].loc[runs["seis"].index], runs[base].loc[runs["seis"].index]
    xa, ya = xy(a.latitude, a.longitude)
    xb, yb = xy(b.latitude, b.longitude)
    h, z = np.hypot(xa - xb, ya - yb) * 1000, np.abs(a.depth.to_numpy() - b.depth.to_numpy())
    # events both relocate to the same latitude, longitude and depth to the digits GrowClust prints
    # (growclust.f90, format 860: 1e-5 degrees, 1 m)
    same = np.all([np.round(a[c].to_numpy(float) * u) == np.round(b[c].to_numpy(float) * u)
                   for c, u in (("latitude", 1e5), ("longitude", 1e5), ("depth", 1.0))], axis=0)
    members = [set(map(frozenset, t[t.relocated].groupby("cluster").groups.values())) for t in (a, b)]
    largest = [max(m, key=len) for m in members]
    return dict(run=name, against=base, events=len(a), relocated=int(a.relocated.sum()), against_relocated=int(b.relocated.sum()),
                identical_to_the_print=int((same & a.relocated.to_numpy(bool) & b.relocated.to_numpy(bool)).sum()),
                relocated_in_one_only=int((a.relocated != b.relocated).sum()), clusters=len(members[0]),
                against_clusters=len(members[1]), clusters_with_the_same_events=len(members[0] & members[1]),
                largest_cluster=len(largest[0]), against_largest_cluster=len(largest[1]),
                events_shared_by_the_largest=len(largest[0] & largest[1]),
                **{f"{q}_{c}_m": float(np.percentile(v, p)) for c, v in (("horizontal", h), ("depth", z))
                   for q, p in (("p50", 50), ("p90", 90), ("p99", 99), ("largest", 100))})


comparison = [pairwise(*w) for w in ((ORIGINAL, "seis"), (DOUBLE, "seis"), (ROUNDED, "seis"), (ORIGINAL, ROUNDED),
                                     (DOUBLE, ROUNDED), (DOUBLE, ORIGINAL))]
by = {(c["run"], c["against"]): c for c in comparison}

# --- The page's numbers from each program (scripts/15, 18 and 23) -----------------------------------------
hdd = pd.read_pickle(OUT / "hypodd_table.pkl").set_index("event_id")
hdd = hdd[hdd.relocated]
C, AZ = xy(35.73, -117.56), 145.0


def page(t):
    r = t[t.relocated]
    j = r[["latitude", "longitude", "depth"]].join(hdd[["latitude", "longitude", "depth"]], rsuffix="_h", how="inner")
    x0, y0 = xy(j.latitude, j.longitude)
    x1, y1 = xy(j.latitude_h, j.longitude_h)
    dz = j.depth_h - j.depth
    x, y = xy(r.latitude, r.longitude)
    z = r.depth.to_numpy() / 1000
    al, ac = rotate(x - C[0], y - C[1], AZ)
    nx, ny = xy(35.957, -117.392)
    north = r[np.hypot(x - nx, y - ny) <= 6.0]
    sections = {}
    for p0 in (-16, -8, 0, 8, 16):
        m = (np.abs(al - p0) < 4) & (np.abs(ac) < 4)
        slope = np.polyfit(z[m], ac[m], 1)[0]
        sections[f"{p0:+d}"] = dict(n=int(m.sum()), across_iqr_km=round(float(np.subtract(*np.quantile(ac[m], [0.75, 0.25]))), 2),
                                    apparent_dip_deg=round(float(np.degrees(np.arctan2(1, abs(slope)))), 0),
                                    dips_to="SW" if slope > 0 else "NE")
    return dict(relocated=len(r), clusters=int(r.cluster.nunique()), largest_cluster=int(r.cluster_size.max()),
                hypodd_distance_m={k: round(float(np.quantile(np.hypot(x1 - x0, y1 - y0) * 1000, k)), 0) for k in (0.5, 0.9)},
                hypodd_minus_depth_m={k: round(float(dz.quantile(k)), 0) for k in (0.1, 0.5, 0.9)},
                depth_km={k: round(float(np.quantile(z, k)), 2) for k in (0.05, 0.5, 0.95)}, sections=sections,
                north_cluster=dict(events=len(north), depth_km_p5_50_95=(np.percentile(north.depth, [5, 50, 95]) / 1000).round(1).tolist()))


numbers = {k: page(v) for k, v in runs.items()}
kept, checks = (json.loads((OUT / f"{f}.json").read_text()) for f in ("relocator_comparison", "report_checks"))
s = numbers["seis"]
assert {str(k): v for k, v in s["hypodd_distance_m"].items()} == kept["dh_m"]
assert {str(k): v for k, v in s["depth_km"].items()} == kept["depth_q_GrowClust"]
assert all(s["sections"][k] == kept[f"section_GrowClust_{k}"] for k in s["sections"])
assert s["north_cluster"]["depth_km_p5_50_95"] == checks["north_cluster_growclust_depth_km"]["p5_50_95"]
assert s["clusters"] == summary["growclust"]["n_clusters_ge2"]

# --- From the per-event tables: the differences in and outside seis's largest cluster, and the two originals ---
def summary_m(h, z):
    return {f"{q}_{c}_m": float(np.percentile(v, p)) for c, v in (("horizontal", h), ("depth", z))
            for q, p in (("p50", 50), ("p90", 90), ("largest", 100))}


def distance(a, b):
    """Horizontal distance and depth difference (m) of two tables of positions with the same events."""
    (xa, ya), (xb, yb) = (xy(t.latitude, t.longitude) for t in (a, b))
    return np.hypot(xa - xb, ya - yb) * 1000, b.depth.to_numpy() - a.depth.to_numpy()


def positions(path, run):
    t = pd.read_csv(OUT / path).set_index("event_id")
    return t[[c for c in t if c.endswith(f" ({run})")]].rename(columns=lambda c: c.removesuffix(f" ({run})"))


ours, theirs, double = (positions("oracle_growclust_events.csv", k) for k in ("seis", ORIGINAL, DOUBLE))
h, z = distance(ours, theirs)
merged = (ours.cluster_size == ours.cluster_size.max()).to_numpy()
by_cluster = {}
for label, m in (("in seis's largest cluster", merged), ("the others", ~merged)):
    by_cluster[label] = dict(events=int(m.sum()), **summary_m(h[m], np.abs(z[m])), **{
        f"cluster sizes in the {k}": {str(int(n)): int(c) for n, c in t.cluster_size[m].value_counts().sort_index(ascending=False).items()}
        for k, t in ((ORIGINAL, theirs), (DOUBLE, double))})
hypodd = positions("oracle_hypodd_events.csv", "original").dropna()
pair = theirs[theirs.cluster_size > 1].join(hypodd, rsuffix="_h", how="inner")
h, z = distance(pair, pair[[f"{c}_h" for c in hypodd]].set_axis(list(hypodd), axis=1))
originals = dict(events=len(pair), **summary_m(h, np.abs(z)), median_hypodd_minus_depth_m=float(np.median(z)))

# --- Tolerances and verdict ------------------------------------------------------------------------------
# seis's GrowClust tests against the single-precision original on its EXAMPLE (PORTING.md, "Tolerances":
# percentiles over all events, relocated or not), as studies 02 and 16 use them
CAPS = dict(p50_horizontal_m=1.5, p50_depth_m=1.5, p90_horizontal_m=30, p90_depth_m=60, p99_horizontal_m=75, p99_depth_m=600)
c = by[ORIGINAL, "seis"]
mismatch = c["relocated_in_one_only"] / c["events"]
tolerances = [dict(criterion="relocated in one program only", tolerance="<= 0.5 %", observed=mismatch, met=mismatch <= 0.005)] + [
    dict(criterion=k, tolerance=f"<= {v} m", observed=c[k], met=c[k] <= v) for k, v in CAPS.items()]
# deviations 1 and 2 together: the double-precision original against seis on the original's rounded
# model, within a printed unit (1 m in depth; 1e-5 degrees each way, 1.4 m at this latitude)
d = by[DOUBLE, ROUNDED]
explained = d["relocated_in_one_only"] == 0 and d["largest_horizontal_m"] <= 1.5 and d["largest_depth_m"] <= 1.0
report = dict(settings=dict(min_cc=MIN_CC, n_bootstrap=0, seed=1, differential_times=len(times)),
              comparison=comparison, original_against_seis_by_cluster=by_cluster,
              original_hypodd_against_original_growclust=originals, page=numbers, tolerances=tolerances,
              double_precision_flags=(STUDY / "build/growclust_f64/flags.txt").read_text().strip(),
              verdicts=dict(growclust="agrees within tolerance" if all(t["met"] for t in tolerances)
                            else "differs: documented deviation" if explained else "differs: not explained"))
(OUT / "oracle_growclust.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(comparison).T.to_string())
print(json.dumps(strict({k: report[k] for k in ("page", "tolerances", "verdicts")} | {"seconds": seconds}), indent=1))
