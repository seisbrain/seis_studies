# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""An independent check of the waveform polarities, which have no oracle: seis.pick.polarity implements
the published equations of Pugh et al. (2016), and seis's About the pickers note ("First-motion
polarity") names no program to compare with.

The equations are evaluated here in numpy, as in studies 02 and 15, on the verticals of
scripts/17_polarity.py prepared by ObsPy instead of seis (linear detrend, 5 % taper of at most 1 s,
causal 1 Hz high-pass), for both of the study's settings: each pick's own uncertainty with the default
onset offset, and 0.02 s with none. Each pick's p_up must equal seis's within 1e-9, and its polarity be
the same.

Writes results/oracle_polarity.json.
"""

from pathlib import Path
import json
import math
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import obspy  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import erf, ndtr  # noqa: E402
import seis  # noqa: E402
from seis import pick  # noqa: E402
from common import OUT, ROOT, batches, load_tables, tapered  # noqa: E402

warnings.simplefilter("ignore")
Q, NOISE, TOL = pick.DEFAULTS["polarity"]["min_probability"], pick.DEFAULTS["polarity"]["noise_window"], 1e-9
SETTINGS = {"own_uncertainty": ("own", pick.DEFAULTS["polarity"]["pick_offset"]), "fixed_0.02s_offset0": (0.02, 0.0)}

# --- The verticals: seis's preparation as the study runs it, and ObsPy's ------------------------------
verticals, theirs, largest = [], [], 0.0
for _, batch in batches():
    raw = batch.select(channel="HHZ")
    prepared = tapered(raw.detrend("time")).tr.filter("highpass", freq=1.0).load()
    # (ObsPy works on traces of the same samples.)
    for before, after in zip(*(s.to_obspy().sort() for s in (raw, prepared)), strict=True):
        assert before.id == after.id and before.stats.starttime.ns == after.stats.starttime.ns
        tr = obspy.Trace(np.array(before.data, dtype=float), dict(
            network=before.stats.network, station=before.stats.station, location=before.stats.location,
            channel=before.stats.channel, starttime=before.stats.starttime, sampling_rate=before.stats.sampling_rate))
        tr.detrend("linear").taper(0.05, max_length=1.0).filter("highpass", freq=1.0)
        scale = np.abs(tr.data).max()
        if scale:
            largest = max(largest, float(np.abs(np.asarray(after.data, float) - tr.data).max() / scale))
        theirs.append(tr)
    verticals.extend(prepared)
stream = seis.Spool(verticals)

# --- seis, as scripts/17_polarity.py runs it ------------------------------------------------------------
ev = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id.tolist()
sub = load_tables("tables_grow").select(ev)
p_picks = sub.picks[sub.picks.phase_hint == "P"].assign(polarity="").reset_index(drop=True)
runs = {label: pick.polarity(stream, p_picks, overwrite=True, pick_uncertainty=u, pick_offset=None if u == "own" else o)
        for label, (u, o) in SETTINGS.items()}
kept = load_tables("tables_wfpol").picks.set_index("resource_id").polarity
mine = runs["fixed_0.02s_offset0"].set_index("resource_id").polarity
assert (mine.fillna("") == kept.reindex(mine.index).fillna("")).all()
committed = json.loads((OUT / "polarity_compare.json").read_text())
DEC = ["positive", "negative"]
for label, r in runs.items():
    assert int(r.polarity.isin(DEC).sum()) == committed[label]["measured_decided"], label

# --- The equations, evaluated here ------------------------------------------------------------------------
by_station = {}
for tr in theirs:
    by_station.setdefault((tr.stats.network, tr.stats.station), []).append(tr)


def traces_of(p, t):
    """The verticals of the pick's station, location and band and instrument codes that hold its time.
    Of overlapping ones seis takes the first that holds the windows too."""
    return [tr for tr in by_station.get((p.network, p.station), [])
            if (not p.location or tr.stats.location == p.location) and (not p.channel or tr.stats.channel[:2] == p.channel[:2])
            and tr.stats.starttime <= t <= tr.stats.endtime]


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


def p_up(tr, steps, t, sigma_t, offset, other=False):
    """p_up of a pick at time ``t``, NaN when its windows leave the trace, and whether the onset window
    starts on a sample. The noise window then ends just before that sample (``other``: on it)."""
    x, fs = tr.data, tr.stats.sampling_rate
    mu = (t - tr.stats.starttime) + offset * sigma_t
    a, b = mu - 10 * sigma_t, mu + 10 * sigma_t
    on_sample = abs(a * fs - round(a * fs)) < 1e-6
    i1 = round(a * fs) + other if on_sample else math.ceil(a * fs)
    i0 = i1 - round(NOISE * fs)
    k0, k1 = math.floor(a * fs), math.ceil(b * fs)
    if i0 < 0 or k1 > len(x) - 1:
        return np.nan, False
    sigma = x[i0:i1].std()
    run, first, last = steps
    k = np.arange(k0, k1)
    delta = x[last[run[k]] + 1] - x[first[run[k]]]
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = np.where(sigma > 0, 0.5 * (1 + erf(delta / (2 * sigma))),
                        np.where(delta > 0, 1.0, np.where(delta < 0, 0.0, 0.5)))
    lo, hi = np.maximum(k / fs, a), np.minimum((k + 1) / fs, b)
    mass = ndtr((hi - mu) / sigma_t) - ndtr((lo - mu) / sigma_t)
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


def own(p):
    """A pick's own uncertainty (s): its time's, else the mean of the lower and upper, else 0.01."""
    if np.isfinite(p.uncertainty):
        return float(p.uncertainty)
    pair = getattr(p, "lower_uncertainty", np.nan), getattr(p, "upper_uncertainty", np.nan)
    return float(np.mean(pair)) if np.isfinite(pair).all() else pick.DEFAULTS["polarity"]["pick_uncertainty"]


rows, cache = [], {}
for n, p in enumerate(p_picks.itertuples()):
    t = obspy.UTCDateTime(ns=int(np.datetime64(p.time, "ns").astype(np.int64)))
    for s, (u, offset) in SETTINGS.items():
        row = dict(row=n, setting=s, p_up_check=np.nan)
        for tr in traces_of(p, t):
            if id(tr) not in cache:
                cache[id(tr)] = turning_steps(tr.data)
            given = tr, cache[id(tr)], t, own(p) if u == "own" else u, offset
            value, on_sample = p_up(*given)
            if np.isfinite(value):
                other = p_up(*given, other=True)[0] if on_sample else np.nan
                # seis gives up a decided polarity of a pick after the first motion
                late = max(value, 1 - value) >= Q and after_first_motion(
                    tr.data, tr.stats.sampling_rate, t - tr.stats.starttime + offset * given[3], given[3])
                if late:
                    value, other = 0.5, 0.5 if on_sample else np.nan
                row |= dict(p_up_check=value, on_sample=on_sample, p_up_other=other, late=late)
                break
        rows.append(row)
check = pd.DataFrame(rows).set_index(["setting", "row"])


def decided(p):
    return np.where(np.isnan(p), "", np.where(p >= Q, "positive", np.where(1 - p >= Q, "negative", "undecidable")))


report = dict(
    preparation=dict(traces=len(theirs), largest_relative_difference=largest, tolerance=1e-9,
                     oracle=f"ObsPy {obspy.__version__}: detrend('linear'), taper(0.05, max_length=1.0), "
                            "filter('highpass', freq=1.0)"))
for s, r in runs.items():
    c = check.loc[s]
    a, b = r.p_up.to_numpy(float), c.p_up_check.to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)
    # the other reading, the noise window ending on the sample that the onset window starts on
    other = np.abs(a - c.p_up_other.to_numpy(float))
    on_sample = c.on_sample.eq(True).to_numpy() & both
    mine, here = r.polarity.fillna("").to_numpy(dtype=object), decided(b)
    report[s] = dict(picks=len(r), measured_by_seis=int(np.isfinite(a).sum()), evaluated_here=int(np.isfinite(b).sum()),
                     measured_by_both=int(both.sum()), tolerance=TOL, after_the_first_motion=int(c.late.eq(True).sum()),
                     beyond_the_tolerance=int((d[both] > TOL).sum()), largest_p_up_difference=float(d[both].max()),
                     onset_windows_starting_on_a_sample=int(on_sample.sum()),
                     with_the_noise_window_ending_on_that_sample=dict(
                         beyond_the_tolerance=int((other[on_sample] > TOL).sum()),
                         largest_p_up_difference=float(other[on_sample].max())),
                     same_polarities=int((mine == here)[both].sum()), decided=dict(
                         seis=int(np.isin(mine, DEC).sum()), here=int(np.isin(here, DEC).sum())))
passed = largest <= 1e-9 and all(
    r["measured_by_seis"] == r["evaluated_here"] == r["measured_by_both"] == r["same_polarities"]
    and not r["beyond_the_tolerance"] for r in (report[s] for s in SETTINGS))
report["verdicts"] = {"polarity": f"none: no original program; independent check {'passed' if passed else 'failed'}"}
(OUT / "oracle_polarity.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(report, indent=1))
