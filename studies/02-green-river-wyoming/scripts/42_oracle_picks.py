# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of section 4's picks and polarities.

- PhaseNet (scripts/12_phasenet.py): seis.pick.seisbench.pick hands an ObsPy copy of seis's stream
  to SeisBench's model.classify and turns its picks into a table. The oracle is SeisBench alone, as
  study 14 runs it: each event's records read by ObsPy (obspy.read), the same channels, the same
  PhaseNet weights from the same cache, model.classify with the same thresholds. Every pick of every
  window is compared, and the study's matching with predicted arrivals is repeated on both tables;
  on seis's it must reproduce results/phasenet_picks.pkl and phasenet_extra.pkl.
- The waveform preprocessing before the polarities (scripts/11_polarity.py: split, linear detrend,
  5 % taper of at most 1 s, 1 Hz high-pass on the verticals) against ObsPy's, trace by trace.
- The polarities (seis.pick.polarity, Pugh et al. 2016) have no oracle (seis's About the pickers
  note, "First-motion polarity"). As in study 15, their equations are evaluated independently in
  numpy, here on the traces ObsPy preprocessed, with the study's pick_uncertainty=0.02 and
  pick_offset=0, and compared with seis's, rerun here, which must reproduce results/polarity_wf.pkl.
  A sample at the pick's onset-window start belongs to the window here, as in seis; the other
  choice (the noise window ends on it) is evaluated beside it and reported.

Writes results/oracle_phasenet.csv (the picks both programs made), oracle_polarity_check.csv and
oracle_picks.json.
"""

from pathlib import Path
import json
import math
import os
import pickle
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
STUDY = Path(__file__).resolve().parents[1]
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(STUDY / "data/seisbench"))
import numpy as np  # noqa: E402
import obspy  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import erf, ndtr  # noqa: E402
import seis  # noqa: E402
import seisbench  # noqa: E402  (reads SEISBENCH_CACHE_ROOT on import)
import seisbench.models as sbm  # noqa: E402
import torch  # noqa: E402
from seis import core, pick  # noqa: E402
from seis.core import geo, traveltime  # noqa: E402
from seis.pick import seisbench as sb  # noqa: E402
from common import (  # noqa: E402
    DATA, DETAIL_START, OUT, load_tables, load_wf_inventory, one_sensor, p_picks_with_phase, read_event_stream, tapered,
    uuss_model)

warnings.simplefilter("ignore")
tables, cid = load_tables()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
H = hyp["results"]["fixed_terms"]
ARGS = dict(P_threshold=0.3, S_threshold=0.3)
KEY = ["event_id", "network", "station", "location", "phase_hint", "time"]


def mseed(comcat_id):
    f = DATA / "waveforms" / f"{comcat_id}.mseed"
    return f if f.exists() and f.stat().st_size else None


# --- PhaseNet: seis as scripts/12_phasenet.py runs it, and SeisBench alone ---------------------
model = sbm.PhaseNet.from_pretrained("original", version_str="2")
oracle_model = sbm.PhaseNet.from_pretrained("original", version_str="2")
velocity_model, inv = uuss_model(datum=1990.0), load_wf_inventory()
sta = core.station_table(inv).drop_duplicates(["network", "station"]).set_index(["network", "station"])


def match(ev, pk):
    """The study's two lists from an event's picks (scripts/12_phasenet.py): the picks nearest the
    predicted P and S arrivals, and the later P picks at the two closest stations."""
    o = H.loc[ev]
    t0 = pd.Timestamp(o.time)
    rows, extra = [], []
    for (net, s), g in pk.groupby(["network", "station"]):
        if (net, s) not in sta.index:
            continue
        r = sta.loc[(net, s)]
        d, _, _ = geo.gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)
        for ph in ("P", "S"):
            tt, _ = traveltime.first_arrival(velocity_model, o.depth, d, ph,
                                             receiver_depth=min(max(-r.elevation, -1990.0), o.depth))
            expected = t0 + pd.Timedelta(seconds=tt + hyp["terms"].get((s, ph), 0.0) - hyp["elev"].get((s, ph), 0.0))
            gp = g[g.phase_hint == ph]
            if len(gp) == 0:
                continue
            dt = (gp.time - expected).dt.total_seconds()
            k = dt.abs().idxmin()
            if abs(dt[k]) <= (1.5 if ph == "P" else 3.0):
                rows.append(dict(event_id=ev, network=net, station=s, location=gp.loc[k, "location"], phase=ph,
                                 time=gp.loc[k, "time"], strength=gp.loc[k, "strength"], dist=d, pred_res=dt[k]))
    for r in pk[pk.station.isin(["SVWY", "GAWY"]) & (pk.phase_hint == "P")].itertuples():
        after = (r.time - t0).total_seconds()
        if after > 8.0:
            extra.append(dict(event_id=ev, station=r.station, time=r.time, after_s=after, strength=r.strength))
    return rows, extra


mine, theirs = [], []
matched = {"seis": ([], []), "SeisBench": ([], [])}
for ev in H.index[H.time >= DETAIL_START]:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    pk = sb.pick(model, one_sensor(st).select(channel="[HBE]H?"), **ARGS)
    mine.append(pk[["network", "station", "location", "channel", "phase_hint", "time", "strength"]].assign(event_id=ev))
    out = oracle_model.classify(one_sensor(obspy.read(mseed(cid[ev]))).select(channel="[HBE]H?"), **ARGS)
    codes = [p.trace_id.split(".") for p in out.picks]
    theirs.append(pd.DataFrame(dict(
        event_id=ev, network=[c[0] for c in codes], station=[c[1] for c in codes], location=[c[2] for c in codes],
        phase_hint=[p.phase for p in out.picks], time=pd.to_datetime([p.peak_time.ns for p in out.picks], unit="ns"),
        strength=[float(p.peak_value) for p in out.picks])))
    for name, picks_ in (("seis", pk), ("SeisBench", theirs[-1])):
        for whole, part in zip(matched[name], match(ev, picks_)):
            whole += part
mine, theirs = pd.concat(mine, ignore_index=True), pd.concat(theirs, ignore_index=True)
matched = {k: tuple(pd.DataFrame(x) for x in v) for k, v in matched.items()}
study_pn, study_extra = (pd.read_pickle(OUT / f"phasenet_{k}.pkl") for k in ("picks", "extra"))
for a, b in zip(matched["seis"], (study_pn.drop(columns="comcat_id"), study_extra)):
    pd.testing.assert_frame_equal(a, b)


def as_set(table):
    """A table's rows, whatever their order (its distances are 0-dimensional arrays)."""
    return {tuple(x.item() if hasattr(x, "item") else x for x in row) for row in table.itertuples(index=False, name=None)}


m = mine.merge(theirs, on=KEY, how="outer", suffixes=("", "_oracle"), indicator=True)
both = m[m._merge == "both"]
strength = (both.strength - both.strength_oracle).abs()
m.drop(columns="_merge").assign(found_by=m._merge.map({"both": "both", "left_only": "seis", "right_only": "SeisBench"})).to_csv(
    OUT / "oracle_phasenet.csv", index=False)
phasenet = dict(
    oracle=f"SeisBench {seisbench.__version__} (torch {torch.__version__}): PhaseNet.from_pretrained('original', "
           "version_str='2').classify(obspy.read(records).select(channel='[HBE]H?'), P_threshold=0.3, S_threshold=0.3)",
    weights=oracle_model.weights_version, windows=int(mine.event_id.nunique()), picks=len(mine), oracle_picks=len(theirs),
    seis_only=int((m._merge == "left_only").sum()), oracle_only=int((m._merge == "right_only").sum()),
    same_station_phase_and_time=len(both), identical_strength=int((strength == 0).sum()),
    largest_strength_difference=float(strength.max()) if len(both) else None,
    study_matched_picks=len(study_pn), oracle_matched_picks=len(matched["SeisBench"][0]),
    same_matched_picks=as_set(matched["seis"][0]) == as_set(matched["SeisBench"][0]),
    study_later_picks=len(study_extra), oracle_later_picks=len(matched["SeisBench"][1]),
    same_later_picks=as_set(matched["seis"][1]) == as_set(matched["SeisBench"][1]),
    torch_threads=torch.get_num_threads())
phasenet["verdict"] = ("identical" if len(both) == len(mine) == len(theirs) and (strength == 0).all()
                       and phasenet["same_matched_picks"] and phasenet["same_later_picks"] else "differs: not explained")

# --- The polarities: preprocessing against ObsPy, and the equations evaluated here --------------
OFFSET, NOISE, Q, SIGMA = 0.0, 1.0, 0.7, 0.02  # the study's pick_offset and pick_uncertainty
picks = p_picks_with_phase(tables)
o = tables.origins[tables.origins.preferred].set_index("event_id")
keep_ev = set(o.index[(o.time >= DETAIL_START)]) | {e for e, c in cid.items() if c in ("uu50109970", "uu50194715")}
study_pol = pd.read_pickle(OUT / "polarity_wf.pkl")


def preprocess_obspy(st):
    """ObsPy's steps, trace by trace as ObsPy's Stream methods apply them; a trace of no samples (one in
    the 2000 file), which ObsPy cannot filter, is kept as it is, as seis keeps it."""
    out = obspy.Stream()
    for tr in st.select(channel="??Z").split():
        if tr.stats.npts:
            tr.detrend("linear")
            tr.taper(0.05, max_length=1.0)
            tr.filter("highpass", freq=1.0)
        out += tr
    return out


def turning_steps(x):
    """For each step [k, k + 1] of a trace, linear between samples: the change from the turning point
    before the step to the one after it (flat steps take the direction of the next change)."""
    d = np.diff(x)
    s = np.sign(d)
    nz = np.flatnonzero(s)
    nxt = np.searchsorted(nz, np.arange(len(s)))
    s = np.where(s == 0, np.where(nxt < len(nz), s[nz[np.minimum(nxt, len(nz) - 1)]], 0), s)
    run = np.r_[0, np.cumsum(s[1:] != s[:-1])]
    first = np.r_[0, np.flatnonzero(np.diff(run)) + 1]
    last = np.r_[first[1:] - 1, len(s) - 1]
    return run, first, last


def p_up(tr, t, other=False):
    """p_up of a pick at time ``t`` on ``tr`` (study 15's evaluation of the equations), NaN when its
    windows leave the trace, and whether the onset window starts on a sample."""
    x, fs = np.asarray(tr.data, np.float64), tr.stats.sampling_rate
    mu = (t - tr.stats.starttime) + OFFSET * SIGMA
    a, b = mu - 10 * SIGMA, mu + 10 * SIGMA
    i1 = math.ceil(a * fs)
    on_sample = abs(a * fs - round(a * fs)) < 1e-9
    if other and on_sample:
        i1 = round(a * fs) + 1 if i1 == round(a * fs) else round(a * fs)
    i0 = i1 - round(NOISE * fs)
    k0, k1 = math.floor(a * fs), math.ceil(b * fs)
    if i0 < 0 or k1 > len(x) - 1:
        return np.nan, False
    sigma = x[i0:i1].std()
    run, first, last = turning_steps(x)
    k = np.arange(k0, k1)
    delta = x[last[run[k]] + 1] - x[first[run[k]]]
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = np.where(sigma > 0, 0.5 * (1 + erf(delta / (2 * sigma))),
                        np.where(delta > 0, 1.0, np.where(delta < 0, 0.0, 0.5)))
    lo, hi = np.maximum(k / fs, a), np.minimum((k + 1) / fs, b)
    mass = ndtr((hi - mu) / SIGMA) - ndtr((lo - mu) / SIGMA)
    return float((plus * mass).sum() / mass.sum()), on_sample


def after_first_motion(x, fs, onset, sigma_t):
    """Whether seis's rule for late picks holds (the docs of pick.polarity): in the 0.1 s before the expected
    onset (10 pick uncertainties where that is longer) the trace has a peak or trough farther from the mean
    of the noise before than 6 of its standard deviations, and than 0.3 of the next turning point."""
    start = math.ceil((onset - max(0.1, 10 * sigma_t)) * fs - 1e-6)
    at = math.floor(onset * fs + 1e-6)
    noise = x[max(0, start - round(NOISE * fs)) : start]
    away = x - noise.mean()
    run, _, last = turning_steps(x)
    following = last[run[at]] + 1
    turns = last[np.unique(run[start - 1 : at])] + 1
    turns = turns[(turns >= start) & (turns <= at)]
    outward = np.sign(x[turns] - x[turns - 1]) == np.sign(away[turns])
    return bool((outward & (np.abs(away[turns]) > max(6 * noise.std(), 0.3 * abs(away[following])))).any())


def trace_of(st, net, sta, t):
    """The pick's trace by seis's rule: the station's vertical trace that holds the pick's time, of
    overlapping traces the one in which the pick is farthest from the ends (the first of equals)."""
    held = [tr for tr in st if tr.stats.network == net and tr.stats.station == sta
            and tr.stats.starttime <= t <= tr.stats.endtime]
    if not held:
        return None, 0
    margins = [min(t - tr.stats.starttime, tr.stats.endtime - t) for tr in held]
    best = max(margins)
    return held[margins.index(best)], sum(abs(mg - best) < 1e-9 for mg in margins)


pre, rows, rerun, empty = [], [], [], 0
for ev, g in picks[picks.event_id.isin(keep_ev) & (picks.phase_hint == "P")].groupby("event_id"):
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    seis_st = tapered(seis.spool(one_sensor(st).select(channel="??Z")).detrend("time")).tr.filter("highpass", freq=1.0).load()
    # without network XH, as read_event_stream (data/SOURCE.md)
    ob_st = preprocess_obspy(one_sensor(tr for tr in obspy.read(mseed(cid[ev])) if tr.stats.network != "XH"))
    # (seis's records in ObsPy's order; the trace of no samples is not in seis's)
    ours = {}
    for tr in seis_st.to_obspy():
        ours.setdefault((tr.id, tr.stats.starttime.ns), []).append(tr)
    filled = [tr for tr in ob_st if tr.stats.npts]
    assert sum(map(len, ours.values())) == len(filled)
    empty += len(ob_st) - len(filled)
    for b_tr in filled:
        a_tr = ours[b_tr.id, b_tr.stats.starttime.ns].pop(0)
        assert a_tr.id == b_tr.id and a_tr.stats.starttime == b_tr.stats.starttime and len(a_tr.data) == len(b_tr.data)
        a, b = np.asarray(a_tr.data, float), np.asarray(b_tr.data, float)
        scale = np.abs(b).max() if len(b) else 0.0
        pre.append(dict(event_id=ev, trace=b_tr.id, samples=len(b), largest_relative=float(np.abs(a - b).max() / scale)
                        if scale else 0.0))
    rerun.append(pick.polarity(seis_st, g.assign(uu_polarity=g.polarity, polarity=None, channel="", location=""),
                               pick_uncertainty=SIGMA, pick_offset=OFFSET, overwrite=True))
    for r in g.itertuples():
        t = obspy.UTCDateTime(pd.Timestamp(r.time).isoformat())
        tr, equals = trace_of(ob_st, r.network, r.station, t)
        value, on_sample = p_up(tr, t) if tr is not None else (np.nan, False)
        other = p_up(tr, t, other=True)[0] if on_sample else np.nan
        # seis gives up a decided polarity of a pick after the first motion
        late = max(value, 1 - value) >= Q and after_first_motion(
            np.asarray(tr.data, float), tr.stats.sampling_rate, t - tr.stats.starttime + OFFSET * SIGMA, SIGMA)
        if late:
            value, other = 0.5, 0.5 if on_sample else np.nan
        rows.append(dict(event_id=ev, resource_id=r.resource_id, network=r.network, station=r.station, time=r.time,
                         trace=tr.id if tr is not None else "", equally_good_traces=equals, p_up_check=value,
                         window_on_sample=on_sample, p_up_other_side=other, after_first_motion=late))
pre = pd.DataFrame(pre)
chk = pd.DataFrame(rows)
rerun = pd.concat(rerun, ignore_index=True)
pd.testing.assert_frame_equal(rerun, study_pol[rerun.columns])
s = study_pol[["event_id", "resource_id", "polarity", "p_up"]].rename(columns={"polarity": "polarity_seis", "p_up": "p_up_seis"})
chk = chk.merge(s, on=["event_id", "resource_id"], how="outer", indicator=True)
assert (chk._merge == "both").all(), chk._merge.value_counts()
chk = chk.drop(columns="_merge")
TOL = 1e-9
chk["difference"] = (chk.p_up_check - chk.p_up_seis).abs()


def decided(p):
    return np.where(np.isnan(p), None, np.where(p >= Q, "positive", np.where(1 - p >= Q, "negative", "undecidable")))


chk["polarity_check"] = decided(chk.p_up_check.to_numpy(float))
measured = chk.p_up_seis.notna()
evaluated = chk.p_up_check.notna()
both_m = measured & evaluated
other = (chk.p_up_other_side - chk.p_up_seis).abs()[both_m & chk.window_on_sample]  # the other convention
chk.to_csv(OUT / "oracle_polarity_check.csv", index=False)
same = (chk.polarity_check == chk.polarity_seis)[both_m]


def page(pol, uu):
    """The page's polarity numbers (scripts/11_polarity.py) from decisions ``pol`` and UUSS's ``uu``."""
    dec = pol.isin(["positive", "negative"])
    bth = uu.isin(["positive", "negative"]) & dec
    return dict(p_picks=len(pol), decided=int(dec.sum()), negative=int((pol == "negative").sum()),
                positive=int((pol == "positive").sum()), both_decided=int(bth.sum()),
                agreement=float((pol[bth] == uu[bth]).mean()),
                decided_where_uu_undecidable=int((uu.eq("undecidable") & dec).sum()))


uu_pol = study_pol.set_index("resource_id").uu_polarity
seis_page = page(study_pol.polarity, study_pol.uu_polarity)
committed = json.loads((OUT / "polarity_summary.json").read_text())
assert (seis_page["decided"], seis_page["both_decided"], seis_page["decided_where_uu_undecidable"]) == (
    committed["seis_decided"], committed["both_decided"], committed["seis_decided_where_uu_undecidable"])
check_page = page(chk.polarity_check.fillna("null"), chk.resource_id.map(uu_pol))
polarity = dict(
    note="No oracle: the equations of seis's About the pickers note (Pugh et al. 2016) evaluated independently in "
         "numpy on the traces ObsPy preprocessed (scripts/42_oracle_picks.py, after study 15's check)",
    picks=len(chk), measured_by_seis=int(measured.sum()), evaluated_here=int(evaluated.sum()),
    measured_by_both=int(both_m.sum()), only_seis=int((measured & ~evaluated).sum()),
    only_here=int((~measured & evaluated).sum()),
    onset_windows_starting_on_a_sample=int((both_m & chk.window_on_sample).sum()),
    with_that_sample_ending_the_noise_window=dict(
        measured=int(other.notna().sum()), beyond_the_tolerance=int((other > TOL).sum()),
        largest_p_up_difference=float(other.max())),
    picks_with_equally_good_traces=int((chk.equally_good_traces > 1).sum()),
    largest_p_up_difference=dict(tolerance=TOL, observed=float(chk.difference[both_m].max()),
                                 met=bool(chk.difference[both_m].max() <= TOL)),
    beyond_the_tolerance=int((chk.difference[both_m] > TOL).sum()),
    after_the_first_motion=int(chk.after_first_motion.sum()),
    same_decisions=dict(observed=int(same.sum()), of=int(both_m.sum()), met=bool(same.all())),
    page=dict(seis=seis_page, check=check_page))
preprocessing = dict(
    oracle=f"ObsPy {obspy.__version__}: select('??Z'), split(), detrend('linear'), taper(0.05, max_length=1.0), "
           "filter('highpass', freq=1.0)",
    traces=len(pre), events=int(pre.event_id.nunique()), samples=int(pre.samples.sum()),
    largest_relative_difference=float(pre.largest_relative.max()),
    median_largest_relative_difference=float(pre.largest_relative.median()),
    tolerance="each trace's largest difference within 1e-9 of its largest ObsPy sample (double precision, "
              "two implementations of the same filters)",
    empty_traces=empty)
report = dict(phasenet=phasenet, preprocessing=preprocessing, polarity=polarity)
report["verdicts"] = {
    "phasenet": phasenet["verdict"],
    "preprocessing": "identical" if preprocessing["largest_relative_difference"] == 0 else
    "agrees within tolerance" if preprocessing["largest_relative_difference"] <= 1e-9 else "differs: not explained",
    "polarity": "none"}
(OUT / "oracle_picks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False,
                                                  default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
print(json.dumps(report, indent=2, default=str))
