# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the relative relocation: the original GrowClust and hypoDD on the inputs seis
relocated, and independent checks of the correlation delays and the SVWY families.

The script rebuilds the inputs of scripts/14_relocation.py (the events since 2018-08 above 5 km,
their P and S picks, the filtered stream, the catalog and correlation differential times), checks
them and seis's two relocations against results/relocation.pkl, and then:

- Correlation delays: seis's wf.correlation_differential_times is not a rewrite of an earlier
  program, so it has no oracle. As in studies 12 and 16, every lag that goes into the relocation is measured
  again with ObsPy's correlate_template (normalize="full", demeaned) on the same filtered samples:
  event 1's window (0.2 s before to 1 s after its pick, around the pick's nearest sample) against
  event 2's trace within 0.3 s of its pick, on the trace seis's docs name (of overlapping traces,
  the first that holds all the samples needed, of the instrument seis names in the row), the horizontals of an S pick averaged after
  moving each onto the first's lag grid. Its peak is refined here by the cosine of seis's docs
  (Cespedes et al. 1995; the parabola where the cosine would peak above 1.01) and the picks'
  offsets from their nearest samples added: lag and cc must equal seis's within 1e-9 (s). The
  whole-sample peak is reported too (within half a sample of seis's lag, studies 12 and 16's
  check). Pairs whose two traces have different sampling rates (seis resamples one) are counted
  and left out.
- Families: wf.cluster is not a rewrite either. Each pair of the 80 SVWY windows is measured again
  with correlate_template (the first window's samples that stay inside the second at every lag
  within 0.3 s, against the second), refined the same way: the pairs measured (a peak inside the
  lags and positive), lags and coefficients must be seis's within 1e-9. SciPy's average linkage on
  seis's coefficients (distance 1 - cc, 2 for a pair not measured) must give seis's dendrogram
  and clusters, and on the coefficients measured here the same clusters.
- GrowClust: the original (seis's reference build, SEIS_BIN_DIR) through seis's reference wrapper
  on the same differential times. The build of scripts/47_build_growclust_f64.sh, with every
  real in double precision (an experiment), runs too; and seis on the original's
  rounded fine model (deviation 2).
- hypoDD 2.1b (a black box; its source is not read), through seis's reference wrapper, on the
  same catalog and correlation times; also as HYPODD_F64_BIN_DIR's build in double precision, and
  against seis's HypoDD on the same files (scripts/48_build_hypodd_details.sh), as it is (the
  control), with each of two details as hypoDD has them, and with both:
  experiments that test where the differences come from.

Writes results/oracle_delays.csv, oracle_families.csv, oracle_relocation_events.csv and
oracle_relocation.json.
"""

import json
import os
import pickle
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import obspy
import pandas as pd
import seis
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.waveform as wf
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, p_picks_with_phase, read_event_stream, tapered, uuss_model
from obspy.signal.cross_correlation import correlate_template
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from seis import core, locate
from seis.test.reference import growclust as ref_grow
from seis.test.reference import hypodd as ref_hdd

STUDY = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("growclust", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
F64 = STUDY / "build/growclust_f64/growclust_f64"
DETAILS = STUDY / "build/hypodd_details/relocate_files"
# seis's HypoDD on the original's files: as it is (the control), with each detail of the original, with both
DETAILED = {"HypoDD, seis on the original's files": "", "HypoDD, seis with the original's distances": "distances",
            "HypoDD, seis with the original's steps": "steps", "HypoDD, seis with the original's distances and steps": "distances,steps"}
if not (os.environ.get("HYPODD_F64_BIN_DIR") and F64.is_file() and DETAILS.is_file()):
    raise SystemExit("set HYPODD_F64_BIN_DIR and run scripts/47_ and 48_ first (REPRODUCE.md): the verdicts need these builds")
PRE, POST, MAX_LAG, THRESHOLD = 0.2, 1.0, 0.3, 0.7
COMPONENTS = {"P": "Z", "S": "NE12"}
committed = pickle.load(open(OUT / "relocation.pkl", "rb"))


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


# --- The inputs of scripts/14_relocation.py, and seis as it ran ---------------------------------
tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
o = cat.origins[cat.origins.preferred].set_index("event_id")
ids = [e for e in o.index if o.loc[e, "time"] >= DETAIL_START and o.loc[e, "depth"] < 5000]
assert ids == committed["ids"]
picks = p_picks_with_phase(cat)
picks = picks[picks.event_id.isin(ids) & picks.phase_hint.isin(["P", "S"])]
sub = cat.replace(picks=picks).select(ids)
traces = []
for ev in ids:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    traces += list(st.select(channel="[HBE]H?").merge(fill_value=0))
stream = tapered(seis.spool(obspy.Stream(traces)).demean("time"), None).pass_filter(time=(2.0, 15.0)).load()
model = uuss_model()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ct = locate.catalog_differential_times(sub, max_separation=10000.0)
    cc = wf.correlation_differential_times(sub, stream, max_separation=10000.0, pre=PRE, post=POST, max_lag=MAX_LAG)
pd.testing.assert_frame_equal(ct, committed["ct"])
pd.testing.assert_frame_equal(cc, committed["cc"])
dt_all = pd.concat([ct, cc], ignore_index=True)


def moved(result, name):
    """The newly relocated preferred origins, as scripts/14_relocation.py takes them."""
    t = core.to_tables(result)
    oo = t.origins[t.origins.preferred].set_index("event_id")
    return oo[oo.method_id.astype(str).str.contains(name, case=False)]


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    runs = {
        "GrowClust, seis": moved(grow.relocate(sub, inv, model, differential_times=dt_all, fill_cc=0.0, min_good_cc=0.7,
                                               settings={"delmax": 200000.0}).catalog, "growclust"),
        "HypoDD, seis": moved(hdd.relocate(sub, inv, model, differential_times=dt_all, max_station_distance=200000.0, solver="lsqr").catalog, "hypodd"),
    }
for name, key in (("GrowClust, seis", "growclust"), ("HypoDD, seis", "hypodd")):
    want = committed["results"][key]
    assert list(runs[name].index) == list(want.index), name
    for c in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(runs[name][c], want[c], rtol=0, atol=1e-9)
print({k: len(v) for k, v in runs.items()})

# --- Correlation delays: ObsPy's template match on every lag of the relocation --------------------
pick_objects = {str(p.resource_id): p for e in core.to_catalog(sub) for p in e.picks}
by_channel = {}
for tr in stream.to_obspy():
    by_channel.setdefault(tr.id, []).append(tr)


def refine(f, k):
    """The peak offset (samples) and coefficient of a correlation function's peak at sample ``k``,
    by the rule of seis's docs (wf.correlation_differential_times): the cosine through the peak and
    its neighbours, cc = C0 / cos(theta) at most 1; where that cosine would peak above 1.01, the
    parabola; failing that the sample itself. Also which of the three was used."""
    c0, cm, cp = f[k], f[k - 1], f[k + 1]
    cos_w = (cm + cp) / (2 * c0)
    if c0 > 0 and -1 < cos_w < 1:
        w = np.arccos(cos_w)
        theta = np.arctan((cm - cp) / (2 * c0 * np.sin(w)))
        peak = c0 / np.cos(theta)
        if peak <= 1.01:
            return -theta / w, min(peak, 1.0), "cosine"
    denominator = cm - 2 * c0 + cp
    if denominator < 0:
        d = 0.5 * (cm - cp) / denominator
        return d, min(c0 - 0.25 * (cm - cp) * d, 1.0), "parabola"
    return 0.0, c0, "sample"


def window(pick, channel, padding):
    """The samples around ``pick`` on ``channel`` (its code), its fractional offset, the rate and the
    padding (samples), from the first trace of the channel that holds them all."""
    for tr in by_channel.get(channel, []):
        rate = tr.stats.sampling_rate
        centre = (pick.time.ns - tr.stats.starttime.ns) * rate / 1e9
        k = int(np.floor(centre + 0.5))
        pad = round(padding * rate)
        lo, hi = k - round(PRE * rate) - pad, k + round(POST * rate) + pad + 1
        if lo >= 0 and hi <= len(tr):
            return np.asarray(tr.data[lo:hi], dtype=float), centre - k, rate, pad
    return None


def obspy_lag(row):
    """The lag (s) of ObsPy's normalised template match refined by seis's rule, its whole-sample lag
    (as study 12 measures it), the coefficient, the rate, the refinement and a status."""
    functions, shifts, rates = [], [], set()
    pad = rate = None
    for component in COMPONENTS[row.phase]:
        channel = f"{row.network}.{row.station}.{row.location}.{row.channel[:2]}{component}"
        one = window(pick_objects[row.pick_id_1], channel, 0)
        two = window(pick_objects[row.pick_id_2], channel, MAX_LAG)
        if one is None or two is None:
            continue
        rates |= {one[2], two[2]}
        shifts.append(one[1] - two[1])
        if len(rates) > 1:
            break
        f = correlate_template(two[0], one[0], mode="valid", normalize="full", demean=True)
        grid = np.arange(len(f))
        functions.append(np.interp(grid + shifts[0] - shifts[-1], grid, f))
        pad, rate = two[3], two[2]
    if len(rates) > 1:
        return np.nan, np.nan, np.nan, np.nan, "", "different sampling rates"
    if not functions:
        return np.nan, np.nan, np.nan, np.nan, "", "no window"
    f = np.mean(functions, axis=0)
    k = int(np.argmax(f))
    if not 0 < k < len(f) - 1:
        return np.nan, (k - pad + shifts[0]) / rate, f[k], rate, "", "peak at max_lag"
    d, peak, how = refine(f, k)
    return (k + d - pad + shifts[0]) / rate, (k - pad + shifts[0]) / rate, peak, rate, how, "checked"


delays = cc[["event_id_1", "event_id_2", "network", "station", "phase", "cc", "lag"]].copy()
delays[["obspy_lag", "obspy_whole_sample_lag", "obspy_cc", "rate", "refinement", "status"]] = [
    obspy_lag(r) for r in cc.itertuples()]
delays["lag_difference"] = delays.obspy_lag - delays.lag
delays["cc_difference"] = delays.obspy_cc - delays.cc
delays["whole_sample_error"] = (delays.obspy_whole_sample_lag - delays.lag).abs() * delays.rate
delays.to_csv(OUT / "oracle_delays.csv", index=False)
checked = delays[delays.status == "checked"]
EXACT = 1e-9
report = {"delays": dict(
    count=len(delays), cc_from_threshold=int((delays.cc >= THRESHOLD).sum()), checked=len(checked), by_status=delays.status.value_counts().to_dict(),
    by_phase=checked.phase.value_counts().to_dict(), by_refinement=checked.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(checked.lag_difference.abs().max()),
    largest_cc_difference=float(checked.cc_difference.abs().max()),
    within_the_tolerance=int(((checked.lag_difference.abs() <= EXACT) & (checked.cc_difference.abs() <= EXACT)).sum()),
    largest_whole_sample_error=float(checked.whole_sample_error.max()),
    whole_sample_within_half_a_sample=int((checked.whole_sample_error <= 0.5 + 1e-9).sum()),
    tolerance="lag and cc within 1e-9 (s) of seis's, refined by the rule of seis's docs, for every lag that "
              "goes into the relocation, measured at one sampling rate",
    check="passed" if ((checked.lag_difference.abs() <= EXACT).all() and (checked.cc_difference.abs() <= EXACT).all()
                       and len(checked) == (delays.status != "different sampling rates").sum()) else "failed")}
print(report["delays"])

# --- Families: the SVWY windows -------------------------------------------------------------------
fam, windows = committed["family"], committed["windows"]
again = wf.cluster(windows, max_lag=MAX_LAG, linkage="average", min_cc=0.7)
np.testing.assert_array_equal(again.traces.cluster, fam.traces.cluster)
np.testing.assert_allclose(again.pairs.data, fam.pairs.data, rtol=0, atol=0, equal_nan=True)
n = len(windows)


# each window's start from its origin, the reference time trim_to cut it around (s)
starts = [(w.get_array("time")[0] - w.get_array("reference_time")[0]) / np.timedelta64(1, "s") for w in windows]
rate = np.timedelta64(1, "s") / windows[0].get_coord("time").step
pad = round(MAX_LAG * rate)
fam_lag = fam.pairs.get_array("lag")  # a pair that is not measured has no cc
rows, obspy_cc = [], np.full((n, n), np.nan)
for i in range(n):
    for j in range(i + 1, n):
        x, y = np.asarray(windows[i].data[0], float), np.asarray(windows[j].data[0], float)
        assert len(x) == len(y), "windows of one length"
        # the first window's samples that stay inside the second at every lag: pad to len - pad. The
        # second's sample k + m lines up with the first's sample pad + m, so the second is later by
        # (k - pad) / rate plus the difference of the windows' starts from their origins (the second's
        # delay behind the first, the sign of the cluster's lag)
        f = correlate_template(y, x[pad:len(x) - pad], mode="valid", normalize="full", demean=True)
        # and the other way round, as seis compares two windows of one length both ways and takes the mean
        f = (f + correlate_template(x, y[pad:len(y) - pad], mode="valid", normalize="full", demean=True)[::-1]) / 2
        k = int(np.argmax(f))
        measured = 0 < k < len(f) - 1 and f[k] > 0  # a peak at max_lag, or no positive one, is not
        d, peak, how = refine(f, k) if measured else (np.nan, np.nan, "")
        if measured:
            obspy_cc[i, j] = obspy_cc[j, i] = peak
        rows.append(dict(trace=i, other=j, cc=fam.pairs.data[i, j], lag=fam_lag[i, j],
                         measured=bool(np.isfinite(fam.pairs.data[i, j])), obspy_measured=measured, obspy_cc=peak,
                         obspy_lag=starts[j] - starts[i] + (k + d - pad) / rate, refinement=how,
                         obspy_whole_sample_cc=f[k]))
families = pd.DataFrame(rows)
families["lag_difference"] = families.obspy_lag - families.lag
families["cc_difference"] = families.obspy_cc - families.cc
families.to_csv(OUT / "oracle_families.csv", index=False)
measured_pairs = families[families.measured]
distance = 1 - fam.pairs.data
distance[np.isnan(distance)] = 2.0
np.fill_diagonal(distance, 0.0)
scipy_tree = linkage(squareform(distance, checks=False), "average")
scipy_clusters = fcluster(scipy_tree, t=1 - 0.7, criterion="distance")


def same_partition(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return bool(all(len(set(y[x == v])) == 1 for v in set(x)) and all(len(set(x[y == v])) == 1 for v in set(y)))


od = 1 - obspy_cc
od[np.isnan(od)] = 2.0
np.fill_diagonal(od, 0.0)
obspy_clusters = fcluster(linkage(squareform(od, checks=False), "average"), t=1 - 0.7, criterion="distance")
sizes = pd.Series(fam.traces.cluster.to_numpy()).value_counts()
report["families"] = dict(
    windows=n, pairs=len(families), measured_pairs=len(measured_pairs),
    same_pairs_measured=int((families.measured == families.obspy_measured).sum()),
    by_refinement=measured_pairs.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(measured_pairs.lag_difference.abs().max()),
    largest_cc_difference=float(measured_pairs.cc_difference.abs().max()),
    largest_whole_sample_cc_below_seis=float((measured_pairs.cc - measured_pairs.obspy_whole_sample_cc).max()),
    scipy_linkage_largest_difference=float(np.abs(scipy_tree - fam.tree).max()),
    scipy_same_clusters=same_partition(scipy_clusters, fam.traces.cluster.to_numpy()),
    obspy_same_clusters=same_partition(obspy_clusters, fam.traces.cluster.to_numpy()),
    largest_family=int(sizes.max()), obspy_largest_family=int(pd.Series(obspy_clusters).value_counts().max()))
report["families"]["tolerance"] = ("the same pairs measured, lags and cc within 1e-9 (s); SciPy's dendrogram "
                                   "within 1e-12 and the same clusters, from seis's cc and from those here")
report["families"]["check"] = "passed" if (
    report["families"]["same_pairs_measured"] == len(families)
    and report["families"]["largest_lag_difference_s"] <= EXACT and report["families"]["largest_cc_difference"] <= EXACT
    and report["families"]["scipy_linkage_largest_difference"] < 1e-12
    and report["families"]["scipy_same_clusters"] and report["families"]["obspy_same_clusters"]) else "failed"
print(report["families"])

# --- The originals -------------------------------------------------------------------------------
objects = core.to_catalog(sub)

def growclust_run(work, binary=None):
    """The original GrowClust through the wrapper; ``binary``: that folder."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        result = ref_grow.relocate(objects, inv, model, differential_times=dt_all, fill_cc=0.0, min_good_cc=0.7,
                                   settings={"delmax": 200000.0}, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    return moved(result, "growclust")


def hypodd_run(work, binary=None):
    """hypoDD through the wrapper; ``binary``: that folder."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        return moved(ref_hdd.relocate(objects, inv, model, catalog_dt=ct, cross_dt=cc, max_station_distance=200000.0,
                                      solver="lsqr", workdir=work), "hypodd")
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)


def details_run(work, details):
    """seis's HypoDD with ``details`` of the original (scripts/48_build_hypodd_details.sh; "" for none),
    on the files the wrapper wrote for the original in ``work``."""
    subprocess.run([DETAILS, work / "hypoDD.inp", work / "details.csv"], check=True,
                   env=os.environ | {"HYPODD_DETAILS": details})
    out = pd.read_csv(work / "details.csv")
    # the wrapper numbers the events from 1 in the catalog's order, and counts depths from the model's top
    numbers = core.to_tables(objects, read_picks=False).events.event_id.to_numpy()
    top = float(model.to_frame().depth_min.iloc[0])
    return pd.DataFrame({"latitude": out.latitude.to_numpy(), "longitude": out.longitude.to_numpy(),
                         "depth": out.depth_km.to_numpy() * 1000 + top},
                        index=pd.Index(numbers[out.id.to_numpy() - 1], name="event_id"))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs["GrowClust, original"] = growclust_run(tmp / "gc")
        # deviation 2 of seis's GrowClust: the original traces rays in its fine model rounded in
        # vzfine.txt; seis on that model (depths from the original's datum, the mean elevation of
        # its station list)
        datum = float(pd.read_csv(tmp / "gc" / "stlist.txt", sep=r"\s+", header=None)[3].mean())
        fine = sio.read_velocity_model(tmp / "gc" / "vzfine.txt", "growclust.vzmodel").to_frame()
        rounded = seis.GradientModel(**fine.assign(depth=fine.depth - datum))
        runs["GrowClust, seis on the original's rounded model"] = moved(grow.relocate(
            sub, inv, rounded, differential_times=dt_all, fill_cc=0.0, min_good_cc=0.7, settings={"delmax": 200000.0}).catalog, "growclust")
        (tmp / "f64").mkdir()
        (tmp / "f64" / "growclust").symlink_to(F64)
        runs["GrowClust, double-precision original"] = growclust_run(tmp / "gc-f64", tmp / "f64")
        runs["HypoDD, original"] = hypodd_run(tmp / "dd")
        # the same source built in double precision (REPRODUCE.md), an experiment
        runs["HypoDD, double-precision original"] = hypodd_run(tmp / "dd-f64", os.environ["HYPODD_F64_BIN_DIR"])
        for name, details in DETAILED.items():
            runs[name] = details_run(tmp / "dd", details)
start = o.loc[ids]


def frame(run, t):
    j = t[["latitude", "longitude", "depth"]].join(start[["latitude", "longitude", "depth"]], rsuffix="_0",
                                                   how="inner")
    return j.assign(run=run)


events = pd.concat([frame(k, v) for k, v in runs.items()]).rename_axis("event_id").reset_index()
events["comcat_id"] = events.event_id.map(cid)
events.to_csv(OUT / "oracle_relocation_events.csv", index=False)


# --- The page's numbers from each run (scripts/14_relocation.py and 18_report_checks.py) --------
la_ids = start[start.latitude.between(41.53, 41.60) & start.longitude.between(-109.93, -109.83)].index
TOP = float(model.to_frame().depth_min[0])


def page(t):
    j = frame("", t)
    x, y = km_xy(j.latitude, j.longitude)
    x0, y0 = km_xy(j.latitude_0, j.longitude_0)
    la = j[j.index.isin(la_ids)]
    xl, yl = km_xy(la.latitude, la.longitude)
    xl0, yl0 = km_xy(la.latitude_0, la.longitude_0)
    return dict(relocated=len(t), above_input_top=int((t.depth < TOP).sum()),
                most_above_m=float(TOP - t.depth.min()) if (t.depth < TOP).any() else 0.0,
                shift_km_median=float(np.median(np.hypot(x - x0, y - y0))),
                depth_change_m_median=float((j.depth - j.depth_0).median()),
                little_america_n=len(la),
                little_america_iqr_km_before=[float(np.subtract(*np.percentile(v, [75, 25]))) for v in (xl0, yl0)],
                little_america_iqr_km_after=[float(np.subtract(*np.percentile(v, [75, 25]))) for v in (xl, yl)],
                little_america_longitude_median=float(la.longitude.median()),
                little_america_north_south_p5_p95_km=float(np.subtract(*np.percentile(yl, [95, 5]))))


numbers = {k: page(v) for k, v in runs.items()}
for side, dd in (("seis", "seis"), ("original", "original"), ("seis on the original's rounded model", "seis"),
                 ("double-precision original", "original")):
    if f"GrowClust, {side}" not in runs:
        continue
    g, h = runs[f"GrowClust, {side}"], runs[f"HypoDD, {dd}"]
    both = g.index[g.index.isin(la_ids)].intersection(h.index[h.index.isin(la_ids)])
    xg, _ = km_xy(g.loc[both].latitude, g.loc[both].longitude)
    xh, _ = km_xy(h.loc[both].latitude, h.loc[both].longitude)
    numbers[f"GrowClust, {side}"]["little_america_in_both"] = len(both)
    numbers[f"GrowClust, {side}"]["little_america_east_of_hypodd_km_median"] = float(np.median(xg - xh))
# the page's numbers are seis's
summary = json.loads((OUT / "relocation_summary.json").read_text())
checks = json.loads((OUT / "report_checks.json").read_text())
for key, name in (("growclust", "GrowClust, seis"), ("hypodd", "HypoDD, seis")):
    s, mine = summary[key], numbers[name]
    assert (mine["relocated"], mine["above_input_top"], mine["little_america_n"]) == (
        s["relocated"], s["above_input_top"], s["little_america_n"]), key
    assert round(mine["shift_km_median"], 3) == s["shift_km_median"] and round(mine["depth_change_m_median"]) == s[
        "depth_change_m_median"], key
    assert [round(v, 2) for v in mine["little_america_iqr_km_after"]] == s["little_america_iqr_km_after"], key
la = checks["little_america"]
assert round(numbers["HypoDD, seis"]["little_america_longitude_median"], 4) == la["hypodd_longitude_median"]
assert round(numbers["HypoDD, seis"]["little_america_north_south_p5_p95_km"], 2) == la["hypodd_north_south_p5_p95_km"]
assert round(numbers["GrowClust, seis"]["little_america_east_of_hypodd_km_median"], 2) == la[
    "growclust_east_of_hypodd_km_median"]
assert numbers["GrowClust, seis"]["little_america_in_both"] == la["events_in_both"]
report["page"] = numbers


def pairwise(name, base):
    """Run ``name`` against run ``base``: the events each relocates, and the differences (m) over
    those both relocate."""
    a, b = runs[name], runs[base]
    both = a.index.intersection(b.index)
    xa, ya = km_xy(a.loc[both].latitude, a.loc[both].longitude)
    xb, yb = km_xy(b.loc[both].latitude, b.loc[both].longitude)
    h = np.hypot(xa - xb, ya - yb) * 1000
    z = np.abs(a.loc[both].depth.to_numpy() - b.loc[both].depth.to_numpy())
    # over every event of the input (an event not relocated by one side keeps its start there)
    every = start.index
    pa = start[["latitude", "longitude", "depth"]].copy()
    pb = pa.copy()
    pa.loc[a.index, ["latitude", "longitude", "depth"]] = a[["latitude", "longitude", "depth"]]
    pb.loc[b.index, ["latitude", "longitude", "depth"]] = b[["latitude", "longitude", "depth"]]
    xa_, ya_ = km_xy(pa.latitude, pa.longitude)
    xb_, yb_ = km_xy(pb.latitude, pb.longitude)
    h_all = np.hypot(xa_ - xb_, ya_ - yb_) * 1000
    z_all = np.abs(pa.depth - pb.depth).to_numpy()
    # identical: the same latitude, longitude and depth to the digits the original prints (growclust.f90,
    # format 860: 1e-5 degrees and 1 m; hypoDD.reloc: 1e-6 degrees and 1 m)
    unit = 1e5 if name.startswith("GrowClust") else 1e6
    printed = [np.round(t.loc[both, ["latitude", "longitude"]].to_numpy(float) * unit) for t in (a, b)] + [
        np.round(t.loc[both, ["depth"]].to_numpy(float)) for t in (a, b)]
    same = (printed[0] == printed[1]).all(axis=1) & (printed[2] == printed[3]).all(axis=1)
    out = dict(run=name, against=base, identical_to_the_print=[cid[e] for e in both[same]], relocated=len(a), against_relocated=len(b), same_relocated=set(a.index) == set(
        b.index), only_in_run=[cid[e] for e in a.index.difference(b.index)],
        only_in_against=[cid[e] for e in b.index.difference(a.index)], all_events=len(every),
        **{f"all_events_{q}_{c}_m": float(np.percentile(v, int(q[1:])))
           for c, v in (("horizontal", h_all), ("depth", z_all)) for q in ("p50", "p90", "p99")})
    if len(both):
        out.update(median_horizontal_m=float(np.median(h)), largest_horizontal_m=float(h.max()),
                   median_depth_m=float(np.median(z)), largest_depth_m=float(z.max()),
                   largest_horizontal_at=cid[both[int(np.argmax(h))]], largest_depth_at=cid[both[int(np.argmax(z))]])
    return out


report["comparison"] = [pairwise(a, b) for a, b in (
    ("GrowClust, original", "GrowClust, seis"),
    ("GrowClust, double-precision original", "GrowClust, seis"),
    ("GrowClust, seis on the original's rounded model", "GrowClust, seis"),
    ("GrowClust, original", "GrowClust, seis on the original's rounded model"),
    ("GrowClust, double-precision original", "GrowClust, seis on the original's rounded model"),
    ("HypoDD, original", "HypoDD, seis"),
    ("HypoDD, double-precision original", "HypoDD, seis"),
    ("HypoDD, original", "HypoDD, double-precision original"),
    ("HypoDD, seis on the original's files", "HypoDD, seis"),
    *(("HypoDD, double-precision original", name) for name in DETAILED),
    ("HypoDD, original", "HypoDD, seis with the original's distances and steps"))
    if a in runs and b in runs]
by = {(c["run"], c["against"]): c for c in report["comparison"]}
gc = by[("GrowClust, original", "GrowClust, seis")]
dd = by[("HypoDD, original", "HypoDD, seis")]
# The tolerances: seis's GrowClust tests against the single-precision original on its EXAMPLE
# (PORTING.md, "Tolerances": percentiles over all events, relocated or not), and seis's HypoDD tests'
# LSQR caps on HypoDD's example 1
report["tolerances"] = [
    dict(criterion=f"GrowClust: {k}", tolerance=t, observed=v, met=bool(ok)) for k, t, v, ok in (
        ("same events relocated", "all", gc["same_relocated"], gc["same_relocated"]),
        *((f"{q} {c}, all events", f"<= {cap} m", gc[f"all_events_{q}_{c}_m"], gc[f"all_events_{q}_{c}_m"] <= cap)
          for q, c, cap in (("p50", "horizontal", 1.5), ("p50", "depth", 1.5), ("p90", "horizontal", 30),
                            ("p90", "depth", 60), ("p99", "horizontal", 75), ("p99", "depth", 600))))] + [
    dict(criterion="HypoDD: same events relocated", tolerance="all", observed=dd["same_relocated"],
         met=dd["same_relocated"])] + [
    dict(criterion=f"HypoDD: {k}", tolerance=t, observed=dd.get(key), met=bool(dd.get(key, np.inf) < cap))
    for k, key, t, cap in (("largest horizontal", "largest_horizontal_m", "< 0.75 m", 0.75),
                           ("largest depth", "largest_depth_m", "< 2.05 m", 2.05))]
met = {t["criterion"]: t["met"] for t in report["tolerances"]}
# Deviations 1 and 2 of seis's GrowClust together: the original with every real in double precision
# against seis on the original's rounded fine model, within a printed unit (1 m in depth; 1e-5 degrees each way,
# 1.4 m at this latitude)
f64 = by.get(("GrowClust, double-precision original", "GrowClust, seis on the original's rounded model"))
f64_ok = bool(f64 and f64["same_relocated"] and f64.get("largest_horizontal_m", 0) <= 1.5
              and f64.get("largest_depth_m", 0) <= 1.0)
gc_ok = all(v for k, v in met.items() if k.startswith("GrowClust"))
dd_ok = all(v for k, v in met.items() if k.startswith("HypoDD"))
# hypoDD's difference is made of documented deviations of seis's HypoDD (PORTING.md, "Single
# precision", and "Ray tolerance and steps under a layer top": the distances and the step to
# longitude) when, without them, the two agree within the same limits: hypoDD in double precision
# against seis with those two details as hypoDD has them. The control, seis as it is on the same files,
# must give seis's own places to the original's print (1e-6 degrees, 1 m) and miss the limits
dd_same = by[("HypoDD, double-precision original", "HypoDD, seis with the original's distances and steps")]
dd_control = by[("HypoDD, seis on the original's files", "HypoDD, seis")]
dd_files = by[("HypoDD, double-precision original", "HypoDD, seis on the original's files")]
dd_explained = bool(dd_same["same_relocated"] and dd_same["largest_horizontal_m"] < 0.75 and dd_same["largest_depth_m"] < 2.05
                    and dd_control["same_relocated"] and dd_control["largest_horizontal_m"] < 0.1 and dd_control["largest_depth_m"] < 0.5
                    and dd_files["largest_horizontal_m"] >= 0.75)
report["verdicts"] = {
    "correlation delays": "none: no original program",
    "families": "none: no original program",
    "growclust": "agrees within tolerance" if gc_ok else "differs: documented deviation" if f64_ok
    else "differs: not explained",
    "hypodd": "agrees within tolerance" if dd_ok else "differs: documented deviation" if dd_explained
    else "differs: not explained"}
report["builds"] = dict(
    growclust="SEIS_BIN_DIR/growclust: seis's reference build of its vendored GrowClust (CMake Release, -O3)",
    double_precision=(STUDY / "build/growclust_f64/flags.txt").read_text().strip(),
    hypodd="SEIS_BIN_DIR/hypoDD: HypoDD 2.1b, seis's reference build (CMake Release, -O3), run as a black box",
    hypodd_details="seis's HypoDD at the study's commit with the patch of scripts/48_build_hypodd_details.sh")
(OUT / "oracle_relocation.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False,
                                                       allow_nan=False) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(report["comparison"]).drop(columns=["only_in_run", "only_in_against"]).T.to_string())
print(json.dumps(strict({k: report[k] for k in ("page", "tolerances", "verdicts")}), indent=1))
