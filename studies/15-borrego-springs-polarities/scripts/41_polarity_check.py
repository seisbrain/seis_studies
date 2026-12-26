# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""No oracle for the first-motion polarities, so an independent check of their equations.

seis's pick.polarity implements the Bayesian method of Pugh et al. (2016) from the paper's
equations, with no code of any implementation, and seis has no oracle for it (seis's About the
pickers note, "First-motion polarity", and crates/seis-pick/PORTING.md). This script evaluates the equations as that note and pick.polarity's
docstring state them, in numpy, on the records as ObsPy reads them, for every pick seis measured in
the study's two runs (seis's default of 0.01 s, and the picks' own uncertainties), and compares p_up
and the decisions with results/polarity.csv and results/polarity_own_uncertainty.csv.

The equations, for a pick at time tau with standard deviation s (the pick's uncertainty, else the
mean of its lower and upper ones, else 0.01 s; at least one sample), with the defaults pick_offset 0,
noise_length 1 s and min_probability 0.7:
the onset time is normal with mean mu = tau and standard deviation s, cut to mu +- 10*s; the
trace is linear between samples; for an onset in a step of the trace, pol * Delta is the change from
the turning point before the step to the one after it (flat steps take the direction of the next
change); P+ = (1 + erf(pol * Delta / (2 sigma))) / 2, with sigma the standard deviation (ddof 0) of
the noise window, the 1 s of samples before mu - 10*s; p_up is the mean of P+ over the onset time.

Where mu - 10*s falls on a sample (within 1e-9 samples), that sample starts the onset window, the
rule seis's pick.polarity states and applies: the noise window ends before it, and the onset window's
first step starts at it. Where mu + 10*s falls on a sample, the onset window's last step ends at that
sample. The check applies both rules to the sample it rounds to, not to its own floating-point
a * fs or b * fs, which can land on either side.
"""

from pathlib import Path
import json
import math

import numpy as np
import obspy
import pandas as pd
from scipy.special import erf, ndtr

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/borrego-polarity"
OFFSET, NOISE, Q, DEFAULT_SIGMA = 0.0, 1.0, 0.7, 0.01

st = obspy.read(DATA / "waveforms.mseed")
traces = {}
for tr in st:
    traces.setdefault(tr.id, []).append(tr)
cat = obspy.read_events(DATA / "events.xml")
picks = [pk for ev in cat for pk in ev.picks if pk.phase_hint == "P"]


def own_sigma(pk):
    e = pk.time_errors
    if e.uncertainty is not None and math.isfinite(e.uncertainty):
        return e.uncertainty
    if e.lower_uncertainty is not None and e.upper_uncertainty is not None:
        return (e.lower_uncertainty + e.upper_uncertainty) / 2
    return DEFAULT_SIGMA


def on(t):
    """Whether t (in samples) is a sample, within 1e-9 samples."""
    return abs(t - round(t)) < 1e-9


def p_up(pk, sigma_t):
    """p_up of one pick, or NaN when it has no trace or its windows leave the trace, and whether the
    onset window starts on a sample."""
    w = pk.waveform_id
    held = [tr for tr in traces.get(f"{w.network_code}.{w.station_code}.{w.location_code or ''}.{w.channel_code}", [])
            if tr.stats.starttime <= pk.time <= tr.stats.endtime]
    if not held:
        return np.nan, False
    tr = max(held, key=lambda tr: min(pk.time - tr.stats.starttime, tr.stats.endtime - pk.time))
    x, fs = tr.data.astype(np.float64), tr.stats.sampling_rate
    sigma_t = max(sigma_t, 1 / fs)
    mu = (pk.time - tr.stats.starttime) + OFFSET * sigma_t
    a, b = mu - 10 * sigma_t, mu + 10 * sigma_t
    on_sample = on(a * fs)
    # the noise_length * fs samples before the first sample at or after a (a sample at a starts the
    # onset window), and the steps [k, k + 1] that overlap [a, b]
    i1 = round(a * fs) if on_sample else math.ceil(a * fs)
    i0 = i1 - round(NOISE * fs)
    k0 = round(a * fs) if on_sample else math.floor(a * fs)
    k1 = round(b * fs) if on(b * fs) else math.ceil(b * fs)
    if i0 < 0 or k1 > len(x) - 1:
        return np.nan, False
    sigma = x[i0:i1].std()
    d = np.diff(x)
    s = np.sign(d)
    # flat steps take the direction of the next change: fill zeros backwards
    nz = np.flatnonzero(s)
    nxt = np.searchsorted(nz, np.arange(len(s)))
    s = np.where(s == 0, np.where(nxt < len(nz), s[nz[np.minimum(nxt, len(nz) - 1)]], 0), s)
    run = np.r_[0, np.cumsum(s[1:] != s[:-1])]  # the run of same-direction steps of each step
    first = np.r_[0, np.flatnonzero(np.diff(run)) + 1]  # its first step
    last = np.r_[first[1:] - 1, len(s) - 1]  # its last step
    k = np.arange(k0, k1)
    delta = x[last[run[k]] + 1] - x[first[run[k]]]  # from the turning point before to the one after
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = np.where(sigma > 0, 0.5 * (1 + erf(delta / (2 * sigma))), np.where(delta > 0, 1.0, np.where(
            delta < 0, 0.0, 0.5)))
    lo, hi = np.maximum(k / fs, a), np.minimum((k + 1) / fs, b)
    mass = ndtr((hi - mu) / sigma_t) - ndtr((lo - mu) / sigma_t)
    return float((plus * mass).sum() / mass.sum()), on_sample


rows, checks = [], {}
for name, sigma in (("polarity", DEFAULT_SIGMA), ("polarity_own_uncertainty", None)):
    seis = pd.read_csv(OUT / f"{name}.csv", keep_default_na=False, na_values=[""])
    assert len(seis) == len(picks)
    assert (seis.station.to_numpy() == [pk.waveform_id.station_code for pk in picks]).all()
    assert (pd.to_datetime(seis.time).to_numpy() == pd.to_datetime([str(pk.time)[:-1] for pk in picks]).to_numpy()).all()
    sig = [own_sigma(pk) if sigma is None else sigma for pk in picks]
    first = [p_up(pk, s) for pk, s in zip(picks, sig)]
    on_sample = np.array([f[1] for f in first])
    mine = np.array([f[0] for f in first])
    measured = seis.p_up.notna().to_numpy()
    both = measured & np.isfinite(mine)
    def decided(p):
        return np.where(p >= Q, "positive", np.where(1 - p >= Q, "negative", "undecidable"))

    tol = 1e-9
    diff = np.abs(mine - seis.p_up.to_numpy())
    decision = decided(mine)
    same = decision[both] == seis.polarity.to_numpy()[both]
    rows.append(pd.DataFrame(dict(run=name, network=seis.network, station=seis.station, channel=seis.channel,
                                  time=seis.time, p_up_seis=seis.p_up, p_up_check=mine, difference=diff,
                                  window_on_sample=on_sample, polarity_seis=seis.polarity,
                                  polarity_check=np.where(np.isfinite(mine), decision, ""))))
    checks[name] = {
        "measured by seis": int(measured.sum()), "evaluated here": int(np.isfinite(mine).sum()),
        "measured by both": int(both.sum()),
        "onset windows starting on a sample": int((both & on_sample).sum()),
        "largest p_up difference": dict(
            tolerance=tol, observed=float(diff[both].max()), met=bool(diff[both].max() <= tol),
            reason="double precision on both sides; 1e-9 leaves room for sums in another order and another erf"),
        "largest p_up difference, onset windows starting on a sample": float(diff[both & on_sample].max()),
        "largest p_up difference, onset windows not starting on a sample": float(diff[both & ~on_sample].max()),
        "picks beyond the tolerance": int((both & (diff > tol)).sum()),
        "same decisions": dict(tolerance="all", observed=int(same.sum()), met=bool(same.all()))}
pd.concat(rows, ignore_index=True).to_csv(OUT / "oracle_polarity_check.csv", index=False)
(OUT / "oracle_polarity_check.json").write_text(json.dumps(dict(
    note="No oracle: the equations of seis's About the pickers note evaluated independently in numpy on the "
         "records as ObsPy reads them (scripts/41_polarity_check.py)", **checks), indent=2) + "\n")
print(json.dumps(checks, indent=2))
