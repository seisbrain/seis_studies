# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the HypoDD relocations: the original ph2dt and hypoDD (2.1b, run as black boxes:
seis's HypoDD is clean room and the original's source is never read) on the inputs seis relocated.

The wrapper of seis's own oracle tests (seis.test.reference.hypodd) writes the programs' input
files from the same located catalog, stations and model and reads their outputs.

- ph2dt on the catalog's picks against seis's ph2dt_differential_times (scripts/09_hypodd_ct.py),
  row by row: event pair, station, phase, travel times and weight.
- hypoDD on seis's ph2dt rows alone (scripts/09_hypodd_ct.py) and with the correlation times the
  study keeps (scripts/25_hypodd.py), with the same settings and iterations, event by event.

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
from seis.core import to_catalog  # noqa: E402
from seis.test.reference import hypodd as ref_hdd  # noqa: E402
from seis.test.reference.hypodd.core import _read_reloc  # noqa: E402
from common import OUT, comcat_id, hk_model, hypodd_table, inventory, load_tables, rotate, xy  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("ph2dt", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
warnings.simplefilter("ignore")


def strict(x):
    """NaN and infinity (no limit) as null, numpy scalars as Python ones, for JSON."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


# --- The inputs of scripts/09 and 25, and seis as it ran --------------------------------------------
located, inv, model = load_tables("tables_hypo"), inventory(), hk_model()
TOP = float(model.to_frame().depth_min.iloc[0])
ph = pd.read_pickle(OUT / "dt_ph2dt.pkl")
cc, null = pd.read_pickle(OUT / "dt_cc.pkl"), pd.read_pickle(OUT / "dt_cc_null.pkl")
threshold = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(threshold)].drop(columns=["lag", "n_components"], errors="ignore")
del cc, null
summary = json.loads((OUT / "relocation_summary.json").read_text())
assert len(good) == summary["n_cc_kept"] and len(ph) == json.loads((OUT / "ph2dt.json").read_text())["rows"]
CC_TEXT = good.astype({c: str for c in good.select_dtypes("category")})
BOTH = pd.concat([ph, good], ignore_index=True)


def seis_run(times):
    return hypodd_table(hdd.relocate(located, inv, model, differential_times=times, solver="lsqr").catalog).set_index("event_id")


def same(mine, kept):
    kept = pd.read_pickle(OUT / kept).set_index("event_id")
    assert (mine.relocated == kept.relocated).all()
    for c in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(mine[c], kept[c])


CT, ALL = "catalog times", "catalog and correlation times"
ORIGINAL, DOUBLE = "original", "double-precision original"
runs = {(CT, "seis"): seis_run(ph), (ALL, "seis"): seis_run(BOTH)}
same(runs[CT, "seis"], "hypodd_ct_table.pkl")
same(runs[ALL, "seis"], "hypodd_table.pkl")
assert int(runs[CT, "seis"].relocated.sum()) == json.loads((OUT / "hypodd_ct.json").read_text())["relocated"]
assert int(runs[ALL, "seis"].relocated.sum()) == json.loads((OUT / "hypodd.json").read_text())["relocated"]

# --- The originals ----------------------------------------------------------------------------------
objects = to_catalog(located)
by_number = dict(enumerate(located.events.event_id, start=1))  # as the wrapper numbers them


BIN, F64 = os.environ["SEIS_BIN_DIR"], os.environ["HYPODD_F64_BIN_DIR"]


def original(work, binary=BIN, **kw):
    """hypoDD of the folder ``binary`` through the wrapper; its relocated events, depths below sea level."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = binary
    try:
        ref_hdd.relocate(objects, inv, model, solver="lsqr", workdir=work, **kw)
    finally:
        os.environ["SEIS_BIN_DIR"] = BIN
    r = _read_reloc(work / "hypoDD.reloc")
    r = r[r.number.isin(list(by_number))]
    return pd.DataFrame(dict(latitude=r.latitude.to_numpy(), longitude=r.longitude.to_numpy(),
                             depth=r.depth.to_numpy() * 1000 + TOP, relocated=True),
                        index=pd.Index(r.number.map(by_number), name="event_id"))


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
    o = located.origins.query("preferred").set_index("event_id")
    x, y = (pd.Series(np.asarray(v, float) * 1000, o.index) for v in xy(o.latitude, o.longitude))

    def separations(only):
        """The pairs that one program alone has, with the distance between their events (m)."""
        return {f"{comcat_id(i)} {comcat_id(j)}": round(float(np.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 + (o.depth[i] - o.depth[j]) ** 2)), 2)
                for i, j in sorted(only)}

    tt = np.maximum((both.a.round(3) - both.a_o).abs(), (both.b.round(3) - both.b_o).abs())
    return dict(
        seis_rows=len(mine), original_rows=len(theirs), common=len(both), seis_only=int((m["_merge"] == "left_only").sum()),
        original_only=int((m["_merge"] == "right_only").sum()), seis_pairs=len(pairs[0]), original_pairs=len(pairs[1]),
        common_pairs=len(pairs[0] & pairs[1]), separation_m_of_pairs_of_seis_only=separations(pairs[0] - pairs[1]),
        separation_m_of_pairs_of_the_original_only=separations(pairs[1] - pairs[0]), rows_with_the_events_in_the_other_order=int((both.swap != both.swap_o).sum()),
        largest_travel_time_difference_s=float(tt.max()), same_printed_travel_times=int((tt < 5e-7).sum()),
        largest_weight_difference=float((both.weight - both.weight_o).abs().max()))


inputs = {CT: dict(catalog_dt=ph), ALL: dict(catalog_dt=ph, cross_dt=CC_TEXT)}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for k, (data, kw) in enumerate(inputs.items()):
        runs[data, ORIGINAL] = original(tmp / f"dd{k}", **kw)
        # the same source built in double precision (REPRODUCE.md), an experiment
        runs[data, DOUBLE] = original(tmp / f"dd{k}-f64", F64, **kw)
    original(tmp / "ph2dt")
    ph2dt = {"comparison": compare_ph2dt(read_dt_ct(tmp / "ph2dt" / "dt.ct"))}


def judge(c):
    """The same rows; times within 1.1 ms and weights within 5.1e-5 of the printed ones (1 ms, 1e-4) agree within the
    tolerances of seis's own tests."""
    if c["seis_only"] or c["original_only"] or c["largest_weight_difference"] > 5.1e-5:
        return "differs: not explained"
    if c["same_printed_travel_times"] == c["common"]:
        return "identical"
    return "agrees within tolerance" if c["largest_travel_time_difference_s"] <= 1.1e-3 else "differs: not explained"


ph2dt["verdicts"] = {"ph2dt": judge(ph2dt["comparison"])}
(OUT / "oracle_ph2dt.json").write_text(json.dumps(strict(ph2dt), indent=1, allow_nan=False) + "\n")
print(json.dumps(strict(ph2dt), indent=1))

for k, t in runs.items():
    runs[k] = t[t.relocated][["latitude", "longitude", "depth"]]
# The largest differences that seis's HypoDD tests allow by LSQR on HypoDD's example 1 (PORTING.md), as in
# studies 02 and 16
CAPS = dict(largest_horizontal_m=0.75, largest_depth_m=2.05)
NAMES = [n for n in ("seis", ORIGINAL, DOUBLE) if (ALL, n) in runs]
events = pd.concat([runs[ALL, k].add_suffix(f" ({k})") for k in NAMES], axis=1).sort_index()
events.index = events.index.map(comcat_id)
events.round({c: 1 if c.startswith("depth") else 7 for c in events}).to_csv(OUT / "oracle_hypodd_events.csv")


def pairwise(data, name, base):
    a, b = runs[data, name], runs[data, base]
    both = a.index.intersection(b.index)
    xa, ya = xy(a.loc[both].latitude, a.loc[both].longitude)
    xb, yb = xy(b.loc[both].latitude, b.loc[both].longitude)
    h = np.hypot(xa - xb, ya - yb) * 1000
    down = a.loc[both].depth.to_numpy() - b.loc[both].depth.to_numpy()
    z = np.abs(down)
    # the same latitude, longitude and depth to the digits hypoDD prints (1e-6 degrees, 1 m)
    same = np.all([np.round(a.loc[both, c].to_numpy(float) * u) == np.round(b.loc[both, c].to_numpy(float) * u)
                   for c, u in (("latitude", 1e6), ("longitude", 1e6), ("depth", 1.0))], axis=0)
    return dict(data=data, run=name, against=base, beyond_100_m=int(((h > 100) | (z > 100)).sum()),
                beyond_200_m_or_1_km_in_depth=int(((h > 200) | (z > 1000)).sum()),
                beyond_the_limits=int(((h >= CAPS["largest_horizontal_m"]) | (z >= CAPS["largest_depth_m"])).sum()), relocated=len(a), against_relocated=len(b), both=len(both),
                identical_to_the_print=int(same.sum()),
                same_relocated=set(a.index) == set(b.index), median_depth_minus_the_other_m=float(np.median(down)),
                **{f"{q}_horizontal_m": float(np.quantile(h, p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1))},
                **{f"{q}_depth_m": float(np.quantile(z, p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1))})


def apart(a, b, ids):
    """Horizontal and vertical distances (m) between two runs' positions of the events ids; NaN where one has none."""
    a, b = runs[ALL, a].reindex(ids), runs[ALL, b].reindex(ids)
    xa, ya = xy(a.latitude, a.longitude)
    xb, yb = xy(b.latitude, b.longitude)
    return pd.DataFrame(dict(horizontal_m=np.hypot(xa - xb, ya - yb) * 1000, depth_m=(a.depth - b.depth).abs()), index=ids)


# the events that seis and the original place more than 200 m apart horizontally or 1 km in depth
far = apart("seis", ORIGINAL, runs[ALL, "seis"].index)
far = far[(far.horizontal_m > 200) | (far.depth_m > 1000)].sort_values("horizontal_m")
tail = {comcat_id(e): [round(float(v), 1) for v in r] for e, r in zip(far.index, far.to_numpy())}
comparison = [pairwise(data, ORIGINAL, "seis") for data in (CT, ALL)]
by = {c["data"]: c for c in comparison}
comparison += [pairwise(data, DOUBLE, other) for data in (CT, ALL) for other in ("seis", ORIGINAL)]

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


numbers = {run: page(runs[ALL, run]) for run in ("seis", ORIGINAL)}
numbers |= {f"{run}, {CT}": dict(relocated=len(runs[CT, run])) for run in ("seis", ORIGINAL)}
kept, checks = (json.loads((OUT / f"{f}.json").read_text()) for f in ("relocator_comparison", "report_checks"))
s = numbers["seis"]
assert s["in_both"] == kept["n_both"] and s["dz_abs_median_m"] == kept["dz_abs_median_m"]
assert {str(k): v for k, v in s["dh_m"].items()} == kept["dh_m"] and {str(k): v for k, v in s["dz_m"].items()} == kept["dz_m"]
assert s["deeper_by_0_5_to_1_5_km"] == checks["hypodd_minus_growclust_depth_km"]["deeper_in_hypodd_by_0.5_to_1.5"]
assert {str(k): v for k, v in s["depth_km"].items()} == kept["depth_q_HypoDD"]
assert all(s["sections"][k] == kept[f"section_HypoDD_{k}"] for k in s["sections"])

# --- Tolerances and verdicts ---------------------------------------------------------------------------
def within(c):
    return bool(c and c["same_relocated"] and all(c[k] < v for k, v in CAPS.items()))


tolerances, verdicts = [], {}
for data in (CT, ALL):
    c = by[data]
    tolerances += [dict(data=data, criterion="the same events relocated", tolerance="all", observed=c["same_relocated"],
                        met=c["same_relocated"])] + [
        dict(data=data, criterion=k, tolerance=f"< {v} m", observed=c[k], met=c[k] < v) for k, v in CAPS.items()]
    verdicts[f"hypodd, {data}"] = "agrees within tolerance" if within(c) else "differs: not explained"
report = dict(settings=dict(iterations=hdd.SCHEDULE.to_dict("records"), solver="lsqr"),
              inputs=dict(catalog_rows=len(ph), correlation_rows=len(good)), comparison=comparison, tail_horizontal_and_depth_m=tail, page=numbers,
              tolerances=tolerances, verdicts=verdicts)
(OUT / "oracle_hypodd.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(comparison).T.to_string())
print(json.dumps(strict({k: report[k] for k in ("tail_horizontal_and_depth_m", "tolerances", "verdicts")}), indent=1))
