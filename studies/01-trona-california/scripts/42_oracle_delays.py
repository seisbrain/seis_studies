# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Independent checks of the correlation delays and the waveform families, which have no oracle:
wf.correlation_differential_times and wf.cluster are not rewrites of an earlier program.

- Correlation delays: each delay that the relocations use (cc at or above the 99th percentile of the
  noise, scripts/15_relocate.py) is measured again with ObsPy's correlate_template
  (normalize="full", demeaned) on the same filtered samples: event 1's window (0.25 s before to 1 s
  after its pick, around the pick's nearest sample) against event 2's trace within 0.3 s of its pick,
  on the trace seis's docs name (of overlapping traces, the one in which the pick is farthest from
  the ends), the horizontals of an S pick averaged after moving each onto the first's lag grid. Its
  peak is refined here by the cosine of seis's docs (Cespedes et al. 1995; the parabola where the
  cosine would peak above 1.01) and the picks' offsets from their nearest samples added: lag and cc
  must equal seis's within 1e-9 (s). Pairs whose two traces have different sampling rates (seis
  resamples one) are counted and left out.
- Families: each pair of the windows at CI.SLA (scripts/19_swarm_cluster.py) is measured again the
  same way, and SciPy's average linkage on seis's coefficients and on these must give the same
  dendrogram and the same clusters.

The filtered traces of all the events do not fit in memory together with seis's table, so the script
reads them in the batches of scripts/13_cc_dt.py and keeps only the samples around the picks.

Writes results/oracle_families.csv and oracle_delays.json.
"""

from pathlib import Path
import glob
import json
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from obspy.signal.cross_correlation import correlate_template  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
import seis  # noqa: E402
import seis.waveform as wf  # noqa: E402
from seis import locate  # noqa: E402
from common import OUT, ROOT, band_passed, batches, load_tables, tapered, xy  # noqa: E402

warnings.simplefilter("ignore")
PRE, POST, MAX_LAG = (wf.DEFAULTS[k] for k in ("pre", "post", "max_lag"))
assert (PRE, POST, MAX_LAG) == (0.25, 1.0, 0.3)
COMPONENTS = {"P": "Z", "S": "NE12"}
EXACT = 1e-9
KEY = ["event_id_1", "event_id_2", "network", "station", "phase"]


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


# --- The delays the relocations use, with the picks of each (scripts/13 and 15) -------------------
cc, null = pd.read_pickle(OUT / "dt_cc.pkl"), pd.read_pickle(OUT / "dt_cc_null.pkl")
summary = json.loads((OUT / "cc_summary.json").read_text())
assert len(cc) == summary["n_cc"]
threshold = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
assert threshold == {p: summary["null_q"][p]["0.99"] for p in ("P", "S")}
accepted = cc[cc.cc >= cc.phase.astype(str).map(threshold)].reset_index(drop=True)
assert len(accepted) == json.loads((OUT / "relocation_summary.json").read_text())["n_cc_kept"]
accepted[KEY] = accepted[KEY].astype(str)
del cc, null
ids = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id.tolist()
sub = load_tables("tables_hypo").select(ids)
# the study's table keeps no pick ids: the pairs are those of seis's catalog differential times
pairs = locate.catalog_differential_times(sub, max_separation=5000.0)[[*KEY, "pick_id_1", "pick_id_2"]].astype(str)
assert not pairs.duplicated(KEY).any()
accepted = accepted.merge(pairs, on=KEY, how="left", validate="1:1")
assert accepted.pick_id_1.notna().all() and accepted.pick_id_2.notna().all()
del pairs
picks = sub.picks[sub.picks.resource_id.astype(str).isin({*accepted.pick_id_1, *accepted.pick_id_2})]
PICKS = {str(p.resource_id): p for p in picks.itertuples()}


def ns(t):
    """A time in integer nanoseconds (UTCDateTime or datetime64)."""
    return int(t.ns) if hasattr(t, "ns") else int(np.datetime64(t, "ns").astype(np.int64))


# --- The samples around each pick, on the trace seis's docs name ----------------------------------
by_channel = {}  # network, station, location, channel -> its picks
for name, p in PICKS.items():
    for component in COMPONENTS[p.phase_hint]:
        by_channel.setdefault((p.network, p.station, p.location, p.channel[:2] + component), []).append(name)
best = {}  # (pick, component) -> margin, samples, first sample's index, pick position, rate, trace length
for batch_ids, st in batches():
    proc = band_passed(tapered(st.detrend("time")), 1.5, 15.0)
    for tr in proc.to_obspy():
        s = tr.stats
        start, end, rate = ns(s.starttime), ns(s.endtime), s.sampling_rate
        for name in by_channel.get((s.network, s.station, s.location, s.channel), ()):
            t = ns(PICKS[name].time)
            if not start <= t <= end:
                continue
            margin, key = min(t - start, end - t), (name, s.channel[-1])
            if key in best and best[key][0] >= margin:  # the first of equals
                continue
            centre = (t - start) * rate / 1e9
            k = int(np.floor(centre + 0.5))
            reach = round(MAX_LAG * rate)
            lo, hi = max(k - round(PRE * rate) - reach, 0), min(k + round(POST * rate) + reach + 1, len(tr))
            best[key] = (margin, np.array(tr.data[lo:hi], dtype=float), lo, centre, rate, len(tr))
del st, proc


def window(name, component, padding):
    """The samples around a pick on a component with ``padding`` (s) each side, its fractional offset,
    the rate and the padding (samples); None when the window leaves the trace."""
    held = best.get((name, component))
    if held is None:
        return None
    _, data, first, centre, rate, npts = held
    k = int(np.floor(centre + 0.5))
    pad = round(padding * rate)
    lo, hi = k - round(PRE * rate) - pad, k + round(POST * rate) + pad + 1
    return (data[lo - first:hi - first], centre - k, rate, pad) if lo >= 0 and hi <= npts else None


def obspy_lag(row):
    """The lag (s) and coefficient of ObsPy's normalised template match refined by seis's rule, the
    whole-sample lag, the rate, the refinement and a status."""
    functions, shifts, rates = [], [], set()
    pad = rate = None
    for component in COMPONENTS[row.phase]:
        one, two = window(row.pick_id_1, component, 0), window(row.pick_id_2, component, MAX_LAG)
        if one is None or two is None:
            continue
        rates |= {one[2], two[2]}
        if len(rates) > 1:
            return np.nan, np.nan, np.nan, np.nan, "", "different sampling rates"
        shifts.append(one[1] - two[1])
        f = correlate_template(two[0], one[0], mode="valid", normalize="full", demean=True)
        grid = np.arange(len(f))
        functions.append(np.interp(grid + shifts[0] - shifts[-1], grid, f))
        pad, rate = two[3], two[2]
    if not functions:
        return np.nan, np.nan, np.nan, np.nan, "", "no window"
    f = np.mean(functions, axis=0)
    k = int(np.argmax(f))
    if not 0 < k < len(f) - 1:
        return np.nan, (k - pad + shifts[0]) / rate, f[k], rate, "", "peak at max_lag"
    d, peak, how = refine(f, k)
    return (k + d - pad + shifts[0]) / rate, (k - pad + shifts[0]) / rate, peak, rate, how, "checked"


delays = accepted[[*KEY, "cc", "lag"]].copy()
delays[["obspy_lag", "obspy_whole_sample_lag", "obspy_cc", "rate", "refinement", "status"]] = [
    obspy_lag(r) for r in accepted.itertuples()]
delays["lag_difference"] = delays.obspy_lag - delays.lag
delays["cc_difference"] = delays.obspy_cc - delays.cc
delays["whole_sample_error"] = (delays.obspy_whole_sample_lag - delays.lag).abs() * delays.rate
checked = delays[delays.status == "checked"]
within = (checked.lag_difference.abs() <= EXACT) & (checked.cc_difference.abs() <= EXACT)
report = {"delays": dict(
    threshold=threshold, accepted=len(delays), checked=len(checked), by_status=delays.status.value_counts().to_dict(),
    by_phase=checked.phase.value_counts().to_dict(), by_refinement=checked.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(checked.lag_difference.abs().max()),
    largest_cc_difference=float(checked.cc_difference.abs().max()), within_the_tolerance=int(within.sum()),
    largest_whole_sample_error=float(checked.whole_sample_error.max()),
    tolerance="lag and cc within 1e-9 (s) of seis's, refined by the rule of seis's docs, for every accepted "
              "delay measured at one sampling rate",
    check="passed" if within.all() and len(checked) == (delays.status != "different sampling rates").sum() else "failed")}
print(json.dumps(report["delays"], indent=1))

# --- Families: the windows of scripts/19_swarm_cluster.py -------------------------------------------
STA = "SLA"
tables = load_tables("tables_hypo")
o = tables.origins.query("preferred")
x, y = xy(o.latitude, o.longitude)
cx, cy = xy(35.957, -117.392)
near = set(o.event_id[np.hypot(x - cx, y - cy) < 3.0])
ev = pd.read_csv(ROOT / "data/waveform_requests/events.csv")
ev = ev[ev.event_id.isin(near)]
requests = {}
for path in sorted(glob.glob(str(ROOT / "data/waveform_requests/events/req_*"))):
    with open(path) as fh:
        requests[fh.readline().split()[4]] = path.replace("waveform_requests/events", "waveforms/events") + ".mseed"
records = []
for t in ev.time:
    path = requests.get((pd.Timestamp(t) - pd.Timedelta("10s")).strftime("%Y-%m-%dT%H:%M:%S.%f"))
    if path:
        records.extend(seis.spool(path).select(station=STA, channel="HHZ"))
p_picks = tables.picks[tables.picks.event_id.isin(ev.event_id) & (tables.picks.station == STA)
                       & (tables.picks.phase_hint == "P")]
windows = wf.trim_to(seis.Spool(records), p_picks, pre=2.0, post=6.0).detrend("time")
windows = band_passed(tapered(windows, None), 2.0, 12.0)
fam = wf.cluster(windows, max_lag=MAX_LAG, min_cc=0.7, linkage="average")
sizes = pd.Series(fam.traces.cluster.to_numpy()).value_counts()
committed = json.loads((OUT / f"swarm_cluster_{STA}.json").read_text())
assert (len(windows), len(sizes)) == (committed["n_traces"], committed["n_clusters"])
assert {str(k): int(v) for k, v in sizes.items()}.items() >= committed["largest"].items()
assert float(np.median(np.abs(fam.traces.time_shift))) == committed["median_abs_shift_s"]

n = len(windows)
starts = [(w.get_array("time")[0] - w.get_array("reference_time")[0]) / np.timedelta64(1, "s") for w in windows]
rates = [np.timedelta64(1, "s") / w.get_coord("time").step for w in windows]
fam_lag, fam_status = fam.pairs.get_array("lag"), fam.pairs.get_array("status")
rows, obspy_cc = [], np.full((n, n), np.nan)
for i in range(n):
    for j in range(i + 1, n):
        a, b = np.asarray(windows[i].data[0], float), np.asarray(windows[j].data[0], float)
        rate = rates[i]
        assert len(a) == len(b) and rate == rates[j], "windows of one length and rate"
        pad = round(MAX_LAG * rate)
        # the first window's samples that stay inside the second at every lag: pad to len - pad. The
        # lag is the second's delay behind the first, the sign of the cluster's
        f = correlate_template(b, a[pad:len(a) - pad], mode="valid", normalize="full", demean=True)
        k = int(np.argmax(f))
        measured = 0 < k < len(f) - 1 and f[k] > 0  # a peak at max_lag, or no positive one, is not
        d, peak, how = refine(f, k) if measured else (np.nan, np.nan, "")
        if measured:
            obspy_cc[i, j] = obspy_cc[j, i] = peak
        rows.append(dict(trace=i, other=j, cc=fam.pairs.data[i, j], lag=fam_lag[i, j],
                         status=int(fam_status[i, j]), obspy_measured=measured, obspy_cc=peak,
                         obspy_lag=starts[j] - starts[i] + (k + d - pad) / rate, refinement=how))
families = pd.DataFrame(rows)
families["lag_difference"] = families.obspy_lag - families.lag
families["cc_difference"] = families.obspy_cc - families.cc
families.to_csv(OUT / "oracle_families.csv", index=False)


def dendrogram(coefficients):
    distance = 1 - coefficients
    distance[np.isnan(distance)] = 2.0
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), "average")
    return tree, fcluster(tree, t=1 - 0.7, criterion="distance")


def same_partition(u, v):
    u, v = np.asarray(u), np.asarray(v)
    return bool(all(len(set(v[u == i])) == 1 for i in set(u)) and all(len(set(u[v == i])) == 1 for i in set(v)))


tree, scipy_clusters = dendrogram(np.array(fam.pairs.data))
obspy_tree, obspy_clusters = dendrogram(obspy_cc.copy())
both = families[families.status == 0]
r = report["families"] = dict(
    windows=n, pairs=len(families), measured_pairs=len(both), clusters=len(sizes), largest=int(sizes.max()),
    same_pairs_measured=int(((families.status == 0) == families.obspy_measured).sum()),
    by_refinement=both.refinement.value_counts().to_dict(),
    largest_lag_difference_s=float(both.lag_difference.abs().max()),
    largest_cc_difference=float(both.cc_difference.abs().max()),
    scipy_linkage_largest_difference=float(np.abs(tree - fam.linkage).max()),
    obspy_linkage_largest_difference=float(np.abs(obspy_tree - fam.linkage).max()),
    scipy_same_clusters=same_partition(scipy_clusters, fam.traces.cluster.to_numpy()),
    obspy_same_clusters=same_partition(obspy_clusters, fam.traces.cluster.to_numpy()),
    tolerance="the same pairs measured, lags and cc within 1e-9 (s); SciPy's dendrogram within 1e-12 and the "
              "same clusters, from seis's cc and from those here")
r["check"] = "passed" if (
    r["same_pairs_measured"] == len(families) and r["largest_lag_difference_s"] <= EXACT
    and r["largest_cc_difference"] <= EXACT and r["scipy_linkage_largest_difference"] < 1e-12
    and r["obspy_linkage_largest_difference"] < 1e-12
    and r["scipy_same_clusters"] and r["obspy_same_clusters"]) else "failed"
report["verdicts"] = {k: f"none: no original program; independent check {report[k]['check']}" for k in ("delays", "families")}
(OUT / "oracle_delays.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps({k: report[k] for k in ("families", "verdicts")}, indent=1))
