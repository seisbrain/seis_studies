# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the relative relocation: the original GrowClust and hypoDD on the inputs seis
relocated, and independent checks of the correlation delays and the SVWY families.

The script rebuilds the inputs of scripts/14_relocation.py (the events since 2018-08 above 5 km,
their P and S picks, the filtered stream, the catalog and correlation differential times), checks
them and seis's two relocations against results/relocation.pkl, and then:

- Correlation delays: seis's wf.correlation_differential_times is not a rewrite of an earlier
  program, so it has no oracle. As in studies 12 and 16, each accepted lag (cc >= 0.7) is measured
  again with ObsPy's correlate_template (normalize="full", demeaned) on the same filtered samples:
  event 1's window (0.2 s before to 1 s after its pick, around the pick's nearest sample) against
  event 2's trace within 0.3 s of its pick, on the trace seis's docs name (of overlapping traces,
  the one in which the pick is farthest from the ends), the horizontals of an S pick averaged after
  moving each onto the first's lag grid. Its peak is refined here by the cosine of seis's docs
  (Cespedes et al. 1995; the parabola where the cosine would peak above 1.01) and the picks'
  offsets from their nearest samples added: lag and cc must equal seis's within 1e-9 (s). The
  whole-sample peak is reported too (within half a sample of seis's lag, studies 12 and 16's
  check). Pairs whose two traces have different sampling rates (seis resamples one) are counted
  and left out.
- Families: wf.cluster is not a rewrite either. Each pair of the 71 SVWY windows is measured again
  with correlate_template (the first window's samples that stay inside the second at every lag
  within 0.3 s, against the second), refined the same way: the pairs measured (a peak inside the
  lags and positive), lags and coefficients must be seis's within 1e-9. SciPy's average linkage on
  seis's coefficients (distance 1 - cc, 2 for a pair not measured) must give seis's dendrogram
  and clusters, and on the coefficients measured here the same clusters.
- GrowClust: the original (seis's reference build, SEIS_BIN_DIR) through seis's reference wrapper
  on the same differential times, written in full: the wrapper at the study's seis commit prints
  the times to 5 decimals and the coefficients to 4 (seis#55 since writes them in full), so the
  wrapper's writer runs here with those two formats changed, in memory. When
  scripts/47_build_growclust_f64.sh has built the original with every real in double precision
  (an experiment), that runs too; and seis on the original's rounded fine model (deviation 2).
- hypoDD 2.1b (a black box; its source is not read), through seis's reference wrapper, on the
  same catalog and correlation times; when HYPODD_F64_BIN_DIR names hypoDD built with every real in
  double precision (two compiler flags; REPRODUCE.md), an experiment, that runs too. seis also runs
  on the files the wrapper wrote for the original (hdd.io.read_inputs): event.dat's positions to
  1e-4 degree, dt.ct's times to 1 ms and the weights to 4 decimals, as printed there. Both
  programs also stop after one iteration of the first set (correlation data weighted 0.01), with the
  same two experiments, to see where they part.

Writes results/oracle_delays.csv, oracle_families.csv, oracle_relocation_events.csv and
oracle_relocation.json.
"""

import inspect
import json
import os
import pickle
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import pandas as pd
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.waveform as wf
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, p_picks_with_phase, read_event_stream, uuss_model
from obspy.signal.cross_correlation import correlate_template
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from seis import core, locate
from seis.core import to_obspy
from seis.core._relative import event_numbers
from seis.test.reference import growclust as ref_grow
from seis.test.reference import hypodd as ref_hdd
from seis.test.reference.growclust import core as ref_grow_core

STUDY = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("growclust", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
F64 = STUDY / "build/growclust_f64/growclust_f64"
# Optional: hypoDD with -fdefault-real-8 -fdefault-double-8 (compiler flags only; REPRODUCE.md)
HDD_F64 = Path(os.environ["HYPODD_F64_BIN_DIR"]) if os.environ.get("HYPODD_F64_BIN_DIR") else None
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
d = cat.as_dict()
d["picks"] = picks
for k in ("events", "origins", "arrivals", "magnitudes", "amplitudes", "focal_mechanisms"):
    if k in d and d[k] is not None and "event_id" in d[k]:
        d[k] = d[k][d[k].event_id.isin(ids)]
sub = core.EventTables(**d)
traces = []
for ev in ids:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    traces += list(st.select(channel="[HBE]H?").merge(fill_value=0).detrend("demean").taper(0.05).filter(
        "bandpass", freqmin=2.0, freqmax=15.0, zerophase=True))
stream = wf.Stream(traces)
model = uuss_model(datum=1990.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ct = locate.catalog_differential_times(sub, max_separation=10000.0)
    cc = wf.correlation_differential_times(sub, stream, max_separation=10000.0, pre=PRE, post=POST, max_lag=MAX_LAG)
pd.testing.assert_frame_equal(ct, committed["ct"])
pd.testing.assert_frame_equal(cc, committed["cc"])
dt_all = pd.concat([ct.assign(cc=0.0), cc], ignore_index=True)


def moved(result, name):
    """The newly relocated preferred origins, as scripts/14_relocation.py takes them."""
    t = core.to_tables(result)
    oo = t.origins[t.origins.preferred].set_index("event_id")
    return oo[oo.method_id.astype(str).str.contains(name, case=False)]


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    runs = {
        "GrowClust, seis": moved(grow.relocate(sub, inv, model, differential_times=dt_all, min_cc=0.7,
                                               max_station_distance=200000.0), "growclust"),
        "HypoDD, seis": moved(hdd.relocate(sub, inv, model, differential_times=dt_all.assign(
            cc=dt_all.cc.where(dt_all.kind == "cc")), max_distance=200000.0), "hypodd"),
    }
for name, key in (("GrowClust, seis", "growclust"), ("HypoDD, seis", "hypodd")):
    want = committed["results"][key]
    assert list(runs[name].index) == list(want.index), name
    for c in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(runs[name][c], want[c], rtol=0, atol=1e-9)
print({k: len(v) for k, v in runs.items()})

# --- Correlation delays: ObsPy's template match on the accepted lags -----------------------------
pick_objects = {str(p.resource_id): p for e in to_obspy(sub) for p in e.picks}
by_channel = {}
for tr in stream:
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


def window(pick, component, padding):
    """The samples around ``pick`` on ``component``, its fractional offset, the rate and the padding
    (samples), from the trace seis's docs name: of the channel's traces that hold the pick's time,
    the one in which it is farthest from the ends (the first of equals); None when the window
    leaves that trace."""
    seed = pick.waveform_id.get_seed_string()[:-1] + component
    held = [tr for tr in by_channel.get(seed, []) if tr.stats.starttime <= pick.time <= tr.stats.endtime]
    if not held:
        return None
    margins = [min(pick.time - tr.stats.starttime, tr.stats.endtime - pick.time) for tr in held]
    tr = held[margins.index(max(margins))]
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
        one = window(pick_objects[row.pick_id_1], component, 0)
        two = window(pick_objects[row.pick_id_2], component, MAX_LAG)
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


accepted = cc[cc.cc >= THRESHOLD].reset_index(drop=True)
delays = accepted[["event_id_1", "event_id_2", "network", "station", "phase", "cc", "lag"]].copy()
delays[["obspy_lag", "obspy_whole_sample_lag", "obspy_cc", "rate", "refinement", "status"]] = [
    obspy_lag(r) for r in accepted.itertuples()]
delays["lag_difference"] = delays.obspy_lag - delays.lag
delays["cc_difference"] = delays.obspy_cc - delays.cc
delays["whole_sample_error"] = (delays.obspy_whole_sample_lag - delays.lag).abs() * delays.rate
delays.to_csv(OUT / "oracle_delays.csv", index=False)
checked = delays[delays.status == "checked"]
EXACT = 1e-9
report = {"delays": dict(
    accepted=len(delays), checked=len(checked), by_status=delays.status.value_counts().to_dict(),
    by_phase=checked.phase.value_counts().to_dict(), by_refinement=checked.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(checked.lag_difference.abs().max()),
    largest_cc_difference=float(checked.cc_difference.abs().max()),
    within_the_tolerance=int(((checked.lag_difference.abs() <= EXACT) & (checked.cc_difference.abs() <= EXACT)).sum()),
    largest_whole_sample_error=float(checked.whole_sample_error.max()),
    whole_sample_within_half_a_sample=int((checked.whole_sample_error <= 0.5 + 1e-9).sum()),
    tolerance="lag and cc within 1e-9 (s) of seis's, refined by the rule of seis's docs, for every accepted lag "
              "measured at one sampling rate",
    check="passed" if ((checked.lag_difference.abs() <= EXACT).all() and (checked.cc_difference.abs() <= EXACT).all()
                       and len(checked) == (delays.status != "different sampling rates").sum()) else "failed")}
print(report["delays"])

# --- Families: the SVWY windows -------------------------------------------------------------------
fam, windows = committed["family"], committed["windows"]
again = wf.cluster(windows, max_lag=MAX_LAG, linkage="average", min_cc=0.7)
np.testing.assert_array_equal(again.cluster.values, fam.cluster.values)
np.testing.assert_allclose(again.cc.values, fam.cc.values, rtol=0, atol=0, equal_nan=True)
n = len(windows)


def ns(t):
    """A time in integer nanoseconds (UTCDateTime or datetime64)."""
    return int(t.ns) if hasattr(t, "ns") else int(np.datetime64(t, "ns").astype(np.int64))


# each window's start from its origin, the reference time trim_to cut it around (s)
starts = [(ns(tr.stats.starttime) - ns(tr.stats.window.reference_time)) / 1e9 for tr in windows]
rate = windows[0].stats.sampling_rate
pad = round(MAX_LAG * rate)
rows, obspy_cc = [], np.full((n, n), np.nan)
for i in range(n):
    for j in range(i + 1, n):
        x, y = np.asarray(windows[i].data, float), np.asarray(windows[j].data, float)
        assert len(x) == len(y), "windows of one length"
        # the first window's samples that stay inside the second at every lag: pad to len - pad. The
        # second's sample k + m lines up with the first's sample pad + m, so the second moves by
        # -(k - pad) / rate plus the difference of the windows' starts from their origins (the lag
        # to add to the start of the second trace)
        f = correlate_template(y, x[pad:len(x) - pad], mode="valid", normalize="full", demean=True)
        k = int(np.argmax(f))
        measured = 0 < k < len(f) - 1 and f[k] > 0  # a peak at max_lag, or no positive one, is not
        d, peak, how = refine(f, k) if measured else (np.nan, np.nan, "")
        if measured:
            obspy_cc[i, j] = obspy_cc[j, i] = peak
        rows.append(dict(trace=i, other=j, cc=fam.cc.values[i, j], lag=fam.lag.values[i, j],
                         status=int(fam.status.values[i, j]), obspy_measured=measured, obspy_cc=peak,
                         obspy_lag=starts[i] - starts[j] - (k + d - pad) / rate, refinement=how,
                         obspy_whole_sample_cc=f[k]))
families = pd.DataFrame(rows)
families["lag_difference"] = families.obspy_lag - families.lag
families["cc_difference"] = families.obspy_cc - families.cc
families.to_csv(OUT / "oracle_families.csv", index=False)
measured_pairs = families[families.status == 0]
distance = 1 - fam.cc.values.copy()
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
sizes = pd.Series(fam.cluster.values).value_counts()
report["families"] = dict(
    windows=n, pairs=len(families), measured_pairs=len(measured_pairs),
    same_pairs_measured=int(((families.status == 0) == families.obspy_measured).sum()),
    by_refinement=measured_pairs.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(measured_pairs.lag_difference.abs().max()),
    largest_cc_difference=float(measured_pairs.cc_difference.abs().max()),
    largest_whole_sample_cc_below_seis=float((measured_pairs.cc - measured_pairs.obspy_whole_sample_cc).max()),
    scipy_linkage_largest_difference=float(np.abs(scipy_tree - fam.linkage.values).max()),
    scipy_same_clusters=same_partition(scipy_clusters, fam.cluster.values),
    obspy_same_clusters=same_partition(obspy_clusters, fam.cluster.values),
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
objects = to_obspy(sub)
WRAPPER_WRITE = ref_grow_core.write_inputs
_source = inspect.getsource(WRAPPER_WRITE)
assert _source.count("{row.dt:.5f}") == 1 and _source.count("{row.rxcor:.4f}") == 1, "the wrapper's formats"
_namespace = dict(ref_grow_core.__dict__)
exec(compile(_source.replace("{row.dt:.5f}", "{row.dt:.17g}").replace("{row.rxcor:.4f}", "{row.rxcor:.17g}"),
             "write_inputs_full_precision", "exec"), _namespace)
FULL_WRITE = _namespace["write_inputs"]


def growclust_run(work, binary=None, full=True):
    """The original GrowClust through the wrapper; ``binary``: that folder; ``full``: the times and
    coefficients in full, else as the wrapper prints them."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    ref_grow_core.write_inputs = FULL_WRITE if full else WRAPPER_WRITE
    try:
        result = ref_grow.relocate(objects, inv, model, differential_times=dt_all, min_cc=0.7,
                                   max_station_distance=200000.0, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
        ref_grow_core.write_inputs = WRAPPER_WRITE
    return moved(result, "growclust")


# one iteration of seis's first default set (as the wrapper's): correlation data weighted 0.01
FIRST = np.array(hdd.DEFAULTS["iterations_both"][:1], float)
FIRST[0, 0] = 1


def hypodd_run(work, binary=None, **kw):
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(binary or BIN)
    try:
        result = ref_hdd.relocate(objects, inv, model, catalog_dt=ct, cross_dt=cc, max_distance=200000.0,
                                  workdir=work, **kw)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    return moved(result, "hypodd")


def hypodd_on_files(work):
    """seis on the files the wrapper wrote for hypoDD in ``work``; hdd.io.read_inputs keeps their
    frame, depths below the model's top."""
    t = hdd.relocate_tables(**hdd.io.read_inputs(work / "hypoDD.inp"))
    by_number = {v: k for k, v in event_numbers(objects).items()}
    t = t[t.relocated].assign(event_id=t.event_id.astype(int).map(by_number))
    assert t.event_id.notna().all()
    return t.set_index("event_id")[["latitude", "longitude", "depth"]].assign(
        depth=lambda x: x.depth + float(model["depth"].values[0]))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs["GrowClust, original"] = growclust_run(tmp / "gc")
        # deviation 2 of seis's GrowClust: the original traces rays in its fine model rounded in
        # vzfine.txt; seis on that model (depths from the original's datum, the mean elevation of
        # its station list)
        datum = float(pd.read_csv(tmp / "gc" / "stlist.txt", sep=r"\s+", header=None)[3].mean())
        rounded = sio.read_velocity_model(tmp / "gc" / "vzfine.txt", format="growclust.vzmodel", datum=datum,
                                          vpvs_factor=1.74)
        runs["GrowClust, seis on the original's rounded model"] = moved(grow.relocate(
            sub, inv, rounded, differential_times=dt_all, min_cc=0.7, max_station_distance=200000.0), "growclust")
        runs["GrowClust, original, inputs as the wrapper prints them"] = growclust_run(tmp / "gc-printed", full=False)
        if F64.is_file():
            (tmp / "f64").mkdir()
            (tmp / "f64" / "growclust").symlink_to(F64)
            runs["GrowClust, double-precision original"] = growclust_run(tmp / "gc-f64", tmp / "f64")
        runs["HypoDD, original"] = hypodd_run(tmp / "dd")
        runs["HypoDD, original, one iteration"] = hypodd_run(tmp / "dd-1", iterations=FIRST.tolist())
        runs["HypoDD, seis, one iteration"] = moved(hdd.relocate(sub, inv, model, differential_times=dt_all.assign(
            cc=dt_all.cc.where(dt_all.kind == "cc")), max_distance=200000.0, iterations=FIRST), "hypodd")
        if HDD_F64 is not None:
            runs["HypoDD, double-precision original"] = hypodd_run(tmp / "dd-f64", HDD_F64)
        runs["HypoDD, seis on the original's files"] = hypodd_on_files(tmp / "dd")
        # the first iteration again without the inputs' rounding and without single precision
        runs["HypoDD, seis on the original's files, one iteration"] = hypodd_on_files(tmp / "dd-1")
        if HDD_F64 is not None:
            runs["HypoDD, double-precision original, one iteration"] = hypodd_run(
                tmp / "dd-1-f64", HDD_F64, iterations=FIRST.tolist())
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
TOP = float(model.depth.values[0])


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
for side in ("seis", "original"):
    g, h = runs[f"GrowClust, {side}"], runs[f"HypoDD, {side}"]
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
    ("GrowClust, original, inputs as the wrapper prints them", "GrowClust, original"),
    ("HypoDD, original", "HypoDD, seis"),
    ("HypoDD, double-precision original", "HypoDD, seis"),
    ("HypoDD, double-precision original", "HypoDD, original"),
    ("HypoDD, seis on the original's files", "HypoDD, seis"),
    ("HypoDD, original", "HypoDD, seis on the original's files"),
    ("HypoDD, double-precision original", "HypoDD, seis on the original's files"),
    ("HypoDD, original, one iteration", "HypoDD, seis, one iteration"),
    ("HypoDD, double-precision original, one iteration", "HypoDD, original, one iteration"),
    ("HypoDD, double-precision original, one iteration", "HypoDD, seis on the original's files, one iteration")) if a in runs and b in runs]
by = {(c["run"], c["against"]): c for c in report["comparison"]}
gc = by[("GrowClust, original", "GrowClust, seis")]
dd = by[("HypoDD, original", "HypoDD, seis")]
# The tolerances: seis's GrowClust tests against the single-precision original on its EXAMPLE
# (PORTING.md, "Tolerances": percentiles over all events, relocated or not), and seis's HypoDD tests'
# LSQR caps on HypoDD's example 1 (the study's 81 events take LSQR, as both programs choose above 50)
report["tolerances"] = [
    dict(criterion=f"GrowClust: {k}", tolerance=t, observed=v, met=bool(ok)) for k, t, v, ok in (
        ("same events relocated", "mismatch <= 0.5 %", gc["same_relocated"], gc["same_relocated"]),
        *((f"{q} {c}, all events", f"<= {cap} m", gc[f"all_events_{q}_{c}_m"], gc[f"all_events_{q}_{c}_m"] <= cap)
          for q, c, cap in (("p50", "horizontal", 1.5), ("p50", "depth", 1.5), ("p90", "horizontal", 30),
                            ("p90", "depth", 60), ("p99", "horizontal", 75), ("p99", "depth", 600))))] + [
    dict(criterion="HypoDD: same events relocated", tolerance="all", observed=dd["same_relocated"],
         met=dd["same_relocated"])] + [
    dict(criterion=f"HypoDD: {k}", tolerance=t, observed=dd.get(key), met=bool(dd.get(key, np.inf) < cap))
    for k, key, t, cap in (("largest horizontal", "largest_horizontal_m", "< 6.7 m", 6.7),
                           ("largest depth", "largest_depth_m", "< 7.8 m", 7.8))]
met = {t["criterion"]: t["met"] for t in report["tolerances"]}
# Deviations 1 and 2 of seis's GrowClust together: the original with every real in double precision
# against seis on the original's rounded fine model, within a printed unit (1 m in depth; 1e-5 degrees each way,
# 1.4 m at this latitude)
f64 = by.get(("GrowClust, double-precision original", "GrowClust, seis on the original's rounded model"))
f64_ok = bool(f64 and f64["same_relocated"] and f64.get("largest_horizontal_m", 0) <= 1.5
              and f64.get("largest_depth_m", 0) <= 1.0)
# hypoDD's single precision (seis's HypoDD PORTING.md, "Single vs double precision"): the
# double-precision build against seis within the same caps
dd64 = by.get(("HypoDD, double-precision original", "HypoDD, seis"))
dd64_ok = bool(dd64 and dd64["same_relocated"] and dd64.get("largest_horizontal_m", np.inf) < 6.7
               and dd64.get("largest_depth_m", np.inf) < 7.8)
# the same, the original's printed inputs given to seis too: its rounding and single precision together
ddf = by.get(("HypoDD, double-precision original", "HypoDD, seis on the original's files"))
ddf_ok = bool(ddf and ddf["same_relocated"] and ddf.get("largest_horizontal_m", np.inf) < 6.7
              and ddf.get("largest_depth_m", np.inf) < 7.8)
gc_ok = all(v for k, v in met.items() if k.startswith("GrowClust"))
dd_ok = all(v for k, v in met.items() if k.startswith("HypoDD"))
report["verdicts"] = {
    "correlation delays": "none: no original program",
    "families": "none: no original program",
    "growclust": "agrees within tolerance" if gc_ok else "differs: documented deviation" if f64_ok
    else "differs: not explained",
    "hypodd": "agrees within tolerance" if dd_ok else "differs: documented deviation" if dd64_ok or ddf_ok
    else "differs: not explained"}
report["builds"] = dict(
    xcordata="GrowClust's xcordata.txt: dt and rxcor with %.17g (an in-memory copy of the wrapper's write_inputs "
             "with those two formats changed; seis#55 writes them in full since); the run 'inputs as the wrapper "
             "prints them': %.5f and %.4f, bbe14a0's",
    growclust="SEIS_BIN_DIR/growclust: seis's reference build of its vendored GrowClust (CMake Release, -O3)",
    double_precision=(STUDY / "build/growclust_f64/flags.txt").read_text().strip() if F64.is_file() else None,
    hypodd="SEIS_BIN_DIR/hypoDD: HypoDD 2.1b, seis's reference build (CMake Release, -O3), run as a black box",
    hypodd_double_precision="HYPODD_F64_BIN_DIR/hypoDD, the same source built with -O3 -fdefault-real-8 "
                            "-fdefault-double-8" if HDD_F64 else None)
(OUT / "oracle_relocation.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False,
                                                       allow_nan=False) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(report["comparison"]).drop(columns=["only_in_run", "only_in_against"]).T.to_string())
print(json.dumps(strict({k: report[k] for k in ("page", "tolerances", "verdicts")}), indent=1))
