# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the HypoDD relocations: the original ph2dt and hypoDD (2.1b, run as black boxes:
seis's HypoDD is clean room and the original's source is never read) on the inputs seis relocated.

The wrapper of seis's own oracle tests (seis.test.reference.hypodd) writes the programs' input
files from the same located catalog, stations and model and reads their outputs.

- ph2dt on the catalog's picks against seis's ph2dt_differential_times (scripts/09_hypodd_ct.py),
  row by row: event pair, station, phase, travel times and weight. seis leaves out picks whose
  arrival weighs them 0; the original is also given the catalog without them.
- hypoDD on seis's ph2dt rows alone (scripts/09_hypodd_ct.py) and with the correlation times the
  study keeps (scripts/15_relocate.py), with the same settings and iterations, event by event.
- What the differences come from: seis on the files the original read (its printed precision),
  hypoDD with every real in double precision (HYPODD_F64_BIN_DIR, compiler flags only; REPRODUCE.md),
  and hypoDD after its own ph2dt.

Writes results/oracle_ph2dt.json, oracle_hypodd_events.csv and oracle_hypodd.json.
"""

from pathlib import Path
import json
import os
import sys
import tempfile
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
from seis.core import to_obspy  # noqa: E402
from seis.core._relative import event_numbers  # noqa: E402
from seis.test.reference import hypodd as ref_hdd  # noqa: E402
from seis.test.reference.hypodd.core import _read_reloc  # noqa: E402
from common import OUT, comcat_id, hk_model, inventory, load_tables, rotate, xy  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("ph2dt", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
F64 = Path(os.environ["HYPODD_F64_BIN_DIR"]) if os.environ.get("HYPODD_F64_BIN_DIR") else None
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


# --- The inputs of scripts/09 and 15, and seis as it ran --------------------------------------------
located, inv, model = load_tables("tables_hypo"), inventory(), hk_model()
TOP = float(model["depth"].values[0])
ph = pd.read_pickle(OUT / "dt_ph2dt.pkl")
cc, null = pd.read_pickle(OUT / "dt_cc.pkl"), pd.read_pickle(OUT / "dt_cc_null.pkl")
threshold = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(threshold)].drop(columns=["lag", "n_components"], errors="ignore")
del cc, null
summary = json.loads((OUT / "relocation_summary.json").read_text())
assert len(good) == summary["n_cc_kept"] and len(ph) == json.loads((OUT / "ph2dt.json").read_text())["rows"]
CC_TEXT = good.astype({c: str for c in good.select_dtypes("category")})
BOTH = pd.concat([ph, good], ignore_index=True)
SCHEDULE = hdd.DEFAULTS["iterations_both"]


def seis_run(times, **kw):
    out = hdd.relocate_tables(located, inv, model, differential_times=times, **kw)
    return out.set_index("event_id")


def same(mine, kept):
    kept = pd.read_pickle(OUT / kept).set_index("event_id")
    assert (mine.relocated == kept.relocated).all()
    for c in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(mine[c], kept[c])


CT, ALL = "catalog times", "catalog and correlation times"
runs = {(CT, "seis"): seis_run(ph), (ALL, "seis"): seis_run(BOTH, iterations=SCHEDULE)}
same(runs[CT, "seis"], "hypodd_ct_table.pkl")
same(runs[ALL, "seis"], "hypodd_table.pkl")
assert int(runs[CT, "seis"].relocated.sum()) == json.loads((OUT / "hypodd_ct.json").read_text())["relocated"]
assert int(runs[ALL, "seis"].relocated.sum()) == summary["hypodd"]["n_relocated"]

# --- The originals ----------------------------------------------------------------------------------
objects = to_obspy(located)
numbers = event_numbers(objects)
by_number = {v: k for k, v in numbers.items()}


def original(work, binary=None, catalog=objects, **kw):
    """hypoDD through the wrapper; its relocated events, depths below sea level."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        ref_hdd.relocate(catalog, inv, model, workdir=work, **kw)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    r = _read_reloc(work / "hypoDD.reloc")
    r = r[r.number.isin(list(by_number))]
    return pd.DataFrame(dict(latitude=r.latitude.to_numpy(), longitude=r.longitude.to_numpy(),
                             depth=r.depth.to_numpy() * 1000 + TOP, relocated=True),
                        index=pd.Index(r.number.map(by_number), name="event_id"))


def on_files(work):
    """seis on the files the original read (their depths are below the model's top)."""
    out = hdd.relocate_tables(**hdd.io.read_inputs(work / "hypoDD.inp"))
    out = out[out.relocated].assign(event_id=lambda x: x.event_id.astype(int).map(by_number))
    return out.set_index("event_id")[["latitude", "longitude", "depth", "relocated"]].assign(depth=lambda x: x.depth + TOP)


def read_dt_ct(path):
    rows, pair = [], None
    for line in path.read_text().splitlines():
        f = line.split()
        if f[0] == "#":
            pair = by_number[int(f[1])], by_number[int(f[2])]
        else:
            rows.append((*pair, f[0], f[4], float(f[1]), float(f[2]), float(f[3])))
    return pd.DataFrame(rows, columns=["event_id_1", "event_id_2", "station", "phase", "tt_1", "tt_2", "weight"])


def compare_ph2dt(theirs):
    """seis's rows against the original's, each pair in either order, to the printed digits
    (0.001 s; weight 0.0001)."""
    mine = ph[["event_id_1", "event_id_2", "station", "phase", "travel_time_1", "travel_time_2", "weight"]].astype(
        {c: str for c in ("event_id_1", "event_id_2", "station", "phase")})
    mine.columns = theirs.columns
    sides = []
    for t in (mine, theirs):
        swap = t.event_id_1.to_numpy() > t.event_id_2.to_numpy()
        lo, hi = np.where(swap, t.event_id_2, t.event_id_1), np.where(swap, t.event_id_1, t.event_id_2)
        sides.append(t.assign(lo=lo, hi=hi, swap=swap, a=np.where(swap, t.tt_2, t.tt_1), b=np.where(swap, t.tt_1, t.tt_2)))
    key = ["lo", "hi", "station", "phase"]
    assert not any(t.duplicated(key).any() for t in sides)
    m = sides[0].merge(sides[1], on=key, how="outer", suffixes=("", "_o"), indicator=True)
    both = m[m["_merge"] == "both"]
    pairs = [set(zip(t.lo, t.hi)) for t in sides]
    tt = np.maximum((both.a.round(3) - both.a_o).abs(), (both.b.round(3) - both.b_o).abs())
    return dict(
        seis_rows=len(mine), original_rows=len(theirs), common=len(both), seis_only=int((m["_merge"] == "left_only").sum()),
        original_only=int((m["_merge"] == "right_only").sum()), seis_pairs=len(pairs[0]), original_pairs=len(pairs[1]),
        common_pairs=len(pairs[0] & pairs[1]), rows_with_the_events_in_the_other_order=int((both.swap != both.swap_o).sum()),
        largest_travel_time_difference_s=float(tt.max()), same_printed_travel_times=int((tt < 5e-7).sum()),
        largest_weight_difference=float((both.weight.round(4) - both.weight_o).abs().max()))


# the catalog without the picks that its preferred origin (seis's Hypoinverse location) weighs 0
zero, removed = objects.copy(), 0
for e in zero:
    o = e.preferred_origin() or e.origins[-1]
    ids = {str(a.pick_id) for a in o.arrivals if a.time_weight == 0}
    removed += len(ids)
    e.picks = [p for p in e.picks if str(p.resource_id) not in ids]
    o.arrivals = [a for a in o.arrivals if str(a.pick_id) not in ids]

inputs = {CT: dict(catalog_dt=ph), ALL: dict(catalog_dt=ph, cross_dt=CC_TEXT, iterations=[list(r) for r in SCHEDULE])}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for k, (data, kw) in enumerate(inputs.items()):
        runs[data, "original"] = original(tmp / f"dd{k}", **kw)
        runs[data, "seis on the original's files"] = on_files(tmp / f"dd{k}")
        if F64 is not None:
            runs[data, "double-precision original"] = original(tmp / f"f64{k}", F64, **kw)
    runs[CT, "original with its ph2dt"] = original(tmp / "ph2dt")
    runs[CT, "original with its ph2dt, zero-weight picks removed"] = original(tmp / "zero", catalog=zero)
    ph2dt = {"picks_with_weight_0": removed, "as given": compare_ph2dt(read_dt_ct(tmp / "ph2dt" / "dt.ct")),
             "zero-weight picks removed": compare_ph2dt(read_dt_ct(tmp / "zero" / "dt.ct"))}


def rows_identical(c):
    return (c["seis_only"] == c["original_only"] == 0 and c["same_printed_travel_times"] == c["common"]
            and c["largest_weight_difference"] < 5e-5)


ph2dt["verdicts"] = {"ph2dt": "identical" if rows_identical(ph2dt["as given"]) else "differs: seis defect"
                     if rows_identical(ph2dt["zero-weight picks removed"]) else "differs: not explained"}
(OUT / "oracle_ph2dt.json").write_text(json.dumps(strict(ph2dt), indent=1, allow_nan=False) + "\n")
print(json.dumps(strict(ph2dt), indent=1))

for k, t in runs.items():
    runs[k] = t[t.relocated][["latitude", "longitude", "depth"]]
columns = ("seis", "original", "double-precision original")
events = pd.concat([runs[ALL, k].add_suffix(f" ({k})") for k in columns if (ALL, k) in runs], axis=1).sort_index()
events.index = events.index.map(comcat_id)
events.round({c: 1 if c.startswith("depth") else 7 for c in events}).to_csv(OUT / "oracle_hypodd_events.csv")


def pairwise(data, name, base):
    a, b = runs[data, name], runs[data, base]
    both = a.index.intersection(b.index)
    xa, ya = xy(a.loc[both].latitude, a.loc[both].longitude)
    xb, yb = xy(b.loc[both].latitude, b.loc[both].longitude)
    h = np.hypot(xa - xb, ya - yb) * 1000
    z = np.abs(a.loc[both].depth.to_numpy() - b.loc[both].depth.to_numpy())
    # the same latitude, longitude and depth to the digits hypoDD prints (1e-6 degrees, 1 m)
    same = np.all([np.round(a.loc[both, c].to_numpy(float) * u) == np.round(b.loc[both, c].to_numpy(float) * u)
                   for c, u in (("latitude", 1e6), ("longitude", 1e6), ("depth", 1.0))], axis=0)
    return dict(data=data, run=name, against=base, relocated=len(a), against_relocated=len(b), both=len(both),
                identical_to_the_print=int(same.sum()),
                same_relocated=set(a.index) == set(b.index),
                **{f"{q}_horizontal_m": float(np.quantile(h, p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1))},
                **{f"{q}_depth_m": float(np.quantile(z, p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1))})


ORIGINAL, DOUBLE, FILES = "original", "double-precision original", "seis on the original's files"


def apart(a, b, ids):
    """Horizontal and vertical distances (m) between two runs' positions of the events ids; NaN where one has none."""
    a, b = runs[ALL, a].reindex(ids), runs[ALL, b].reindex(ids)
    xa, ya = xy(a.latitude, a.longitude)
    xb, yb = xy(b.latitude, b.longitude)
    return pd.DataFrame(dict(horizontal_m=np.hypot(xa - xb, ya - yb) * 1000, depth_m=(a.depth - b.depth).abs()), index=ids)


# the events that seis and the original place more than 200 m apart horizontally or 1 km in depth, and how far
# the original moves them when only its precision changes
far = apart("seis", ORIGINAL, runs[ALL, "seis"].index)
far = far[(far.horizontal_m > 200) | (far.depth_m > 1000)].sort_values("horizontal_m").index
tail = {f"{a} against {b}": {comcat_id(e): [round(float(v), 1) for v in r] for e, r in zip(far, apart(a, b, far).to_numpy())}
        for a, b in (("seis", ORIGINAL), (DOUBLE, ORIGINAL), (DOUBLE, "seis")) if (ALL, a) in runs}
wanted = [(d, a, b) for d in (CT, ALL) for a, b in (
    (ORIGINAL, "seis"), (DOUBLE, "seis"), (FILES, "seis"), (ORIGINAL, FILES), (DOUBLE, FILES), (DOUBLE, ORIGINAL))] + [
    (CT, "original with its ph2dt", ORIGINAL), (CT, "original with its ph2dt", "seis"),
    (CT, "original with its ph2dt, zero-weight picks removed", ORIGINAL)]
comparison = [pairwise(*w) for w in wanted if (w[0], w[1]) in runs and (w[0], w[2]) in runs]
by = {(c["data"], c["run"], c["against"]): c for c in comparison}

# --- The page's numbers from each program (scripts/18_relocation_figures.py and 23_report_checks.py) --
grow = pd.read_pickle(OUT / "growclust_table.pkl").set_index("event_id")
grow = grow[grow.relocated]
C, AZ = xy(35.73, -117.56), 145.0


def page(t):
    j = grow[["latitude", "longitude", "depth"]].join(t, rsuffix="_h", how="inner")
    x0, y0 = xy(j.latitude, j.longitude)
    x1, y1 = xy(j.latitude_h, j.longitude_h)
    dh, dz = np.hypot(x1 - x0, y1 - y0) * 1000, j.depth_h - j.depth
    x, y = xy(t.latitude, t.longitude)
    z = t.depth.to_numpy() / 1000
    al, ac = rotate(x - C[0], y - C[1], AZ)
    sections = {}
    for p0 in (-16, -8, 0, 8, 16):
        m = (np.abs(al - p0) < 4) & (np.abs(ac) < 4)
        slope = np.polyfit(z[m], ac[m], 1)[0]
        sections[f"{p0:+d}"] = dict(n=int(m.sum()), across_iqr_km=round(float(np.subtract(*np.quantile(ac[m], [0.75, 0.25]))), 2),
                                    apparent_dip_deg=round(float(np.degrees(np.arctan2(1, abs(slope)))), 0),
                                    dips_to="SW" if slope > 0 else "NE")
    return dict(relocated=len(t), in_both=len(j), dh_m={k: round(float(np.quantile(dh, k)), 0) for k in (0.5, 0.9)},
                dz_m={k: round(float(dz.quantile(k)), 0) for k in (0.1, 0.5, 0.9)},
                dz_abs_median_m=float(np.median(np.abs(dz))), deeper_by_0_5_to_1_5_km=int((dz / 1000).between(0.5, 1.5).sum()),
                depth_km={k: round(float(np.quantile(z, k)), 2) for k in (0.05, 0.5, 0.95)}, sections=sections)


numbers = {run: page(runs[ALL, run]) for run in ("seis", ORIGINAL, DOUBLE) if (ALL, run) in runs}
numbers |= {f"{run}, {CT}": dict(relocated=len(runs[CT, run])) for run in ("seis", ORIGINAL, DOUBLE) if (CT, run) in runs}
kept, checks = (json.loads((OUT / f"{f}.json").read_text()) for f in ("relocator_comparison", "report_checks"))
s = numbers["seis"]
assert s["in_both"] == kept["n_both"] and s["dz_abs_median_m"] == kept["dz_abs_median_m"]
assert {str(k): v for k, v in s["dh_m"].items()} == kept["dh_m"] and {str(k): v for k, v in s["dz_m"].items()} == kept["dz_m"]
assert s["deeper_by_0_5_to_1_5_km"] == checks["hypodd_minus_growclust_depth_km"]["deeper_in_hypodd_by_0.5_to_1.5"]
assert {str(k): v for k, v in s["depth_km"].items()} == kept["depth_q_HypoDD"]
assert all(s["sections"][k] == kept[f"section_HypoDD_{k}"] for k in s["sections"])

# --- Tolerances and verdicts ---------------------------------------------------------------------------
# seis's HypoDD tests' LSQR caps on HypoDD's example 1 (as study 02 uses them); 2,658 events take LSQR
CAPS = dict(largest_horizontal_m=6.7, largest_depth_m=7.8)


def within(c):
    return bool(c and c["same_relocated"] and all(c[k] < v for k, v in CAPS.items()))


tolerances, verdicts = [], {}
for data in (CT, ALL):
    c = by[data, ORIGINAL, "seis"]
    tolerances += [dict(data=data, criterion="the same events relocated", tolerance="all", observed=c["same_relocated"],
                        met=c["same_relocated"])] + [
        dict(data=data, criterion=k, tolerance=f"< {v} m", observed=c[k], met=c[k] < v) for k, v in CAPS.items()]
    # a documented deviation (PORTING.md, "Single vs double precision") where the double-precision
    # original agrees within the same caps, with seis or with seis on the original's printed files
    verdicts[f"hypodd, {data}"] = (
        "agrees within tolerance" if within(c) else "differs: documented deviation"
        if within(by.get((data, DOUBLE, "seis"))) or within(by.get((data, DOUBLE, FILES))) else "differs: not explained")
report = dict(settings=dict(iterations=[list(r) for r in SCHEDULE], solver="lsqr (more than 50 events)"),
              inputs=dict(catalog_rows=len(ph), correlation_rows=len(good)), comparison=comparison, tail_horizontal_and_depth_m=tail, page=numbers,
              tolerances=tolerances, verdicts=verdicts, double_precision_build=F64 is not None)
(OUT / "oracle_hypodd.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(comparison).T.to_string())
print(json.dumps(strict({k: report[k] for k in ("tail_horizontal_and_depth_m", "tolerances", "verdicts")}), indent=1))
