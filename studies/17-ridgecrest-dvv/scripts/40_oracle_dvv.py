# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles, stage by stage on seis's own output from the stage before, then end to end.

- Response removal: ObsPy 1.5.2, the reference of seis's response tests, on the same day files and
  StationXML, beside seis's; the rest of the correlation chain is SciPy's, the same code on both.
- dv/v: SeisDvv.jl (with SeisNoise.jl), the original of seis's stretching, WCC and MWCS, through
  `seis.test.reference.dvv` as seis's oracle tests run it, on seis's own daily correlations.
- The switch experiment: seis's window chains of MWCS and WCC copied in NumPy, with SeisNoise's
  taper, SeisDvv's whole-sample delays and its phase unwrapping from 0 Hz switched in one at a time
  (seis-dvv PORTING.md differences 5, 6 and 13), to split every window's difference
  (results/oracle_mwcs_windows.csv, oracle_wcc_windows.csv).
- End to end: ObsPy's velocity through the same correlation code, then SeisDvv, to the daily series
  and the metrics of the study.

Run after the seis scripts: seis is rerun as scripts/01_correlations.py and 02_measure.py run it
and must reproduce the results they wrote exactly. SeisDvv needs Julia (SEIS_JULIA) and the pinned
project (SEIS_SEISDVV_PROJECT, REPRODUCE.md).
"""

from itertools import combinations_with_replacement
from pathlib import Path
import json
import math
import warnings

import numpy as np
import obspy
import pandas as pd
from scipy import fft, signal
import seis
import seis.test.reference.dvv as seisdvv
from seis import dvv

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data" / "ridgecrest-dvv"
OUT = STUDY / "results"
warnings.simplefilter("ignore")
assert seisdvv.have_seisdvv(), "SeisDvv.jl oracle missing: set SEIS_JULIA and SEIS_SEISDVV_PROJECT"


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


# --- The correlations: seis's response removal and ObsPy's, then 01_correlations.py's SciPy ------
inv = seis.read_inventory(DATA / "stations.xml")
obspy_inv = obspy.read_inventory(str(DATA / "stations.xml"))
pairs = list(combinations_with_replacement(range(3), 2))
sos = signal.butter(4, [1, 7], fs=20, btype="bandpass", output="sos")
RESPONSE = dict(output="VEL", taper_fraction=0.005, pre_filt=(0.2, 0.5, 8, 9.5))


def correlate(velocity, n):
    """01_correlations.py's `stack` after the response removal: the same code."""
    x = np.array([signal.resample_poly(v[:144000*n], 1, 2) for v in velocity])
    x = signal.sosfiltfilt(sos, x).reshape(3, n, -1)
    rms = np.sqrt((x*x).mean(axis=-1))
    keep = ((rms > 0) & (rms <= 3*np.median(rms, axis=1, keepdims=True))).all(axis=0)
    if not keep.any():
        return 0, None
    x = signal.sosfiltfilt(sos, np.sign(x[:, keep]))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    spec = fft.rfft(x, n=144000)
    stacks = [fft.irfft((spec[i].conj()*spec[j]).mean(axis=0)) for i, j in pairs]
    return int(keep.sum()), np.array(stacks)[:, np.arange(-400, 401)]


hours, response_rows, correlation_rows = [], [], []
daily = {"seis": {}, "obspy": {}}
for station in ("CLC", "SRT"):
    for key in daily:
        daily[key][station] = {}
    for path in sorted((DATA / f"CI.{station}").glob("*.mseed")):
        date = path.stem.split(".")[-1]
        raw = sorted(seis.spool(path), key=lambda p: p.get_array("channel")[0])
        n = raw[0].shape[1] // 144000
        row = dict(station=station, date=date, hours=n, used=0, obspy_used=0)
        if n:
            vel = seis.Spool(raw).remove_response(inv, **RESPONSE)
            theirs = sorted(obspy.read(str(path)), key=lambda t: t.id)
            assert [t.id for t in theirs] == [p.get_array("seed_id")[0] for p in raw]
            theirs = obspy.Stream(theirs).remove_response(inventory=obspy_inv, **RESPONSE)
            for ours, other in zip(vel, theirs):
                d = np.abs(ours.data[0] - other.data)
                response_rows.append(dict(station=station, date=date, channel=other.stats.channel,
                                          samples=len(d), identical=int((d == 0).sum()),
                                          relative=float(d.max() / np.abs(other.data).max())))
            row["used"], corr = correlate([p.data[0] for p in vel], n)
            row["obspy_used"], other = correlate([t.data for t in theirs], n)
            if row["used"]:
                daily["seis"][station][date] = corr
            if row["obspy_used"]:
                daily["obspy"][station][date] = other
            if row["used"] and row["obspy_used"]:
                d = np.abs(corr - other).max(axis=1) / np.abs(other).max(axis=1)
                correlation_rows.append(dict(station=station, date=date, worst=float(d.max())))
        hours.append(row)
        print(station, date, row["used"], row["obspy_used"], flush=True)
hours = pd.DataFrame(hours)
# The same seis, the same hours as the study's (results/hours.csv).
study_hours = pd.read_csv(OUT / "hours.csv")
assert hours[["station", "date", "hours", "used"]].equals(study_hours[["station", "date", "hours", "used"]])
hours.to_csv(OUT / "oracle_hours.csv", index=False)
response_rows = pd.DataFrame(response_rows)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)
correlation_rows = pd.DataFrame(correlation_rows)
correlation_rows.to_csv(OUT / "oracle_correlations.csv", index=False)

# --- dv/v: seis as 02_measure.py measures it, and SeisDvv.jl on the same correlations -------------
lags = dict(lag_min=2., lag_max=10., side="both")
band = dict(frequency_min=1., frequency_max=7., max_dvv=0.02)
windows = dict(window_length=2., settings=dict(window_step=0.5))
methods = {"stretching": (dvv.stretching, band), "wcc": (dvv.wcc, windows), "mwcs": (dvv.mwcs, band | windows)}
WCC_MAX_DVV = json.loads((OUT / "measurement.json").read_text())["wcc_max_dvv"]  # of each station and pair
# The experiments of seis's oracle tests (tests/oracle_tests/test_dvv.py): WCC searching every
# lag, as SeisDvv does (the study bounds it), and MWCS without seis's window selection (the
# SeisDvv driver applies none: PORTING.md, its selection drops a window only when it fails all three).
UNBOUNDED = {"wcc": dict(max_dvv=np.inf),
             "mwcs": dict(max_dvv=np.inf, settings=dict(windows["settings"], min_coherence=0.0, max_delay_error=np.inf))}
FS, START = 20.0, -20.0
LAG_WINDOW = (lags["lag_min"], lags["lag_max"])
PAIRS = ("EE", "EN", "EZ", "NN", "NZ", "ZZ")


def patch(rows):
    """Correlations, one to a row, as a patch with a channel for each, as 02_measure.py makes it."""
    lag_time = seis.get_coord(start=START, step=1 / FS, shape=rows.shape[1])
    return seis.Patch(rows, coords={"channel": range(len(rows)), "lag_time": lag_time},
                      dims=("channel", "lag_time"))


def options_of(method, station, pair):
    """The options that 02_measure.py gives a method."""
    return methods[method][1] | (dict(max_dvv=WCC_MAX_DVV[station][pair]) if method == "wcc" else {})


def measure(correlations, extra=None):
    """02_measure.py's measurement (with `extra` keywords per method, for the experiments)."""
    rows = []
    for station, days in correlations.items():
        dates = list(days)
        data = np.stack(list(days.values()), axis=1)
        for pair, stacks in zip(PAIRS, data, strict=True):
            ref = patch(stacks.mean(axis=0, keepdims=True))
            current = patch(stacks)
            for method, (function, _) in methods.items():
                options = options_of(method, station, pair) | (extra or {}).get(method, {})
                t = function(ref, current, **lags, **options)
                rows.append(t.assign(date=dates, station=station, pair=pair, method=method))
    return pd.concat(rows, ignore_index=True)


def seisdvv_run(correlations):
    """SeisDvv.jl on every station, pair and method: dv/v and the outputs of each trace."""
    jobs, keys = [], []
    for station, days in correlations.items():
        dates = list(days)
        data = np.stack(list(days.values()), axis=1)
        for pair, stacks in zip(PAIRS, data, strict=True):
            for method in methods:
                params = {"lag_window": LAG_WINDOW, "side": lags["side"], **options_of(method, station, pair)}
                params |= params.pop("settings", {})
                jobs.append(dict(method=method, reference=stacks.mean(axis=0), current=stacks,
                                 sampling_rate=FS, start_lag=START, params=params))
                keys.append((station, pair, method, dates, stacks))
    return list(zip(keys, seisdvv.run(jobs)))


def finer(current, lag, samples, max_dvv, times=32):
    """The current trace on finer samples, as seis reads it between its own (PORTING.md difference
    16; as seis's oracle test recomputes it, in NumPy): the part that stretches up to `max_dvv` read
    and as much again on each side, through a Fourier transform, less the line through its ends;
    what is more fades out."""
    ends = lag[samples[[0, -1]], None] / (1 + np.array([max_dvv, -max_dvv]))
    first = max(math.floor((ends.min() - lag[0]) * FS), 0)
    last = min(math.ceil((ends.max() - lag[0]) * FS), len(lag) - 1)
    more = last - first + 1
    before, after = min(more, first), min(more, len(lag) - 1 - last)
    first, last = first - before, last + after
    part, at = current[first:last + 1], np.arange(last - first + 1)
    line = np.array([part[0], (part[-1] - part[0]) / at[-1]])
    size = fft.next_fast_len(len(part), real=True)
    fade = np.ones(len(part))
    fade[:before] = np.sin(np.pi / 2 * at[:before] / before) ** 2
    fade[len(part) - after:] *= np.sin(np.pi / 2 * at[:after][::-1] / after) ** 2
    spectrum = np.fft.rfft((part - line[0] - line[1] * at) * fade, size)
    if size % 2 == 0:
        spectrum[-1] /= 2
    fine = np.arange(at[-1] * times + 1) / times
    values = np.fft.irfft(spectrum, size * times)[:len(fine)] * times
    return lag[first] + fine / FS, values + line[0] + line[1] * fine


def stretched_cc(reference, fine, lag, samples, e):
    """Pearson's coefficient of the reference and the current trace (its `finer` samples) at
    lag / (1 + e)."""
    return np.corrcoef(reference[samples], np.interp(lag[samples] / (1 + e), *fine))[0, 1]


def mwcs_fit(window_lag, delay, error):
    """seis's MWCS line (seis-dvv mwcs.rs and fit.rs, in NumPy): dv/v is minus the slope of the
    delays against the window lags, weighted by 1 / error^2 (the error at least 1e-9 sample), with
    an intercept."""
    ok = np.isfinite(delay) & np.isfinite(error)
    x, y, w = window_lag[ok], delay[ok], np.maximum(error[ok], 1e-9 / FS) ** -2.0
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return -float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))


def line_dvv(window_lag, delay):
    """An unweighted least-squares line with an intercept, as WCC fits it: minus its slope."""
    x, y = window_lag - window_lag.mean(), delay - delay.mean()
    return -float(np.sum(x * y) / np.sum(x * x))


# --- The switch experiment: seis's window chains of MWCS and WCC in NumPy (seis-dvv mwcs.rs, wcc.rs
# and fit.rs at the study's commit), with the documented differences of SeisNoise.jl's (PORTING.md
# differences 5, 6 and 13) switched in one at a time, from their descriptions. Each window of each
# fit, as both programs measured it, is then split into the part of each difference.
SWITCH_TOLERANCE = 1e-9  # the copies must give SeisDvv's delays (s) and seis's dv/v to this


LINE_RESIDUAL = 1e-10  # fit.rs: a window that is a line to this, relative to its largest value, is zero


def detrended(x):
    """fit.rs `detrend`: each row less its least-squares line, and zero if that leaves only rounding."""
    n = x.shape[-1]
    t = np.arange(n) - (n - 1) / 2
    y = x - x.mean(axis=-1, keepdims=True)
    y = y - (y @ t / (t @ t))[..., None] * t
    line = np.abs(y).max(axis=-1) <= LINE_RESIDUAL * np.abs(x).max(axis=-1)
    return np.where(line[..., None], 0.0, y)


def tapered(x, fraction, seisnoise):
    """fit.rs `Taper`: each end's m = floor(n fraction) samples (at most n / 2) scaled by
    sin^2(pi k / (2 m - 1)), mirrored at the right end. SeisNoise's taper (difference 5): the right
    end multiplies m + 1 samples, from the left end's last weight. Its 20 s cap is not reached."""
    n = x.shape[-1]
    assert n / FS <= 20
    m = min(int(np.floor(n * fraction)), n // 2)
    w = np.sin(np.pi * np.arange(m) / max(2 * m - 1, 1)) ** 2
    full = np.ones(n)
    full[:m] *= w
    full[n - m:] *= w[::-1]
    if seisnoise:
        full[n - 1 - m] *= w[-1]
    return x * full


def mwcs_chain(reference, current, *, seisnoise_taper=False, from_zero=False):
    """mwcs.rs on windows (the last axis of `reference` and `current`): the delay, error and
    coherence of each, with the band's phase, weights and smoothed cross spectrum. `from_zero`
    unwraps the phase from 0 Hz (difference 13) instead of across the band from its lowest bin."""
    n = reference.shape[-1]
    padded = 1 << (int(np.ceil(np.log2(n))) + 2)
    freq = np.arange(padded // 2 + 1) * FS / padded
    in_band = np.flatnonzero((freq >= band["frequency_min"]) & (freq <= band["frequency_max"]))
    lo, hi = in_band[0], in_band[-1]
    half = 5  # seis's smoothing_half_window, the default the study keeps
    last = min(hi + half, padded // 2)

    def spectrum(x):
        return np.fft.rfft(tapered(detrended(x), 0.425, seisnoise_taper), padded)[..., :last + 1]

    def smoothed(a):
        """The moving mean over bins k - half..k + half (truncated at 0 and `last`), bins 0..hi."""
        c = np.concatenate([np.zeros(a.shape[:-1] + (1,), a.dtype), np.cumsum(a, axis=-1)], axis=-1)
        k = np.arange(hi + 1)
        a0, b0 = np.maximum(k - half, 0), np.minimum(k + half, last)
        return (c[..., b0 + 1] - c[..., a0]) / (b0 - a0 + 1)

    fr, fc = spectrum(reference), spectrum(current)
    cross = smoothed(fr * fc.conj())
    pr, pc = smoothed(np.abs(fr) ** 2), smoothed(np.abs(fc) ** 2)
    raw = np.angle(cross)
    raw[..., 0] = 0.0
    first = 0 if from_zero else lo
    turns = np.cumsum(np.floor((np.diff(raw[..., first:hi + 1], axis=-1) + np.pi) / (2 * np.pi)), axis=-1)
    phase = raw[..., first:hi + 1].copy()
    phase[..., 1:] -= 2 * np.pi * turns
    phase = phase[..., lo - first:]
    magnitude = np.abs(cross[..., lo:hi + 1])
    dr, dc = np.sqrt(pr[..., lo:]), np.sqrt(pc[..., lo:])
    with np.errstate(divide="ignore", invalid="ignore"):  # mwcs.rs: coherence 0 where a power is 0
        coherence = np.where((dr > 0) & (dc > 0), np.minimum(magnitude / (dr * dc), 1.0), 0.0)
    c = np.minimum(coherence, 0.99)
    weight = np.sqrt(1 / (1 / c**2 - 1) * np.sqrt(magnitude))
    omega = 2 * np.pi * freq[in_band]
    swv2 = (weight * omega**2).sum(-1)
    delay = (weight * omega * phase).sum(-1) / swv2
    misfit = ((phase - delay[..., None] * omega) ** 2).sum(-1) / (len(omega) - 1)
    error = np.sqrt(misfit * (weight**2 * omega**2).sum(-1) / swv2**2)
    return dict(delay=delay, error=error, coherence=coherence.mean(-1), phase=phase, weight=weight,
                omega=omega, magnitude=magnitude, bin_coherence=coherence)


def interpolated(ym, y0, yp):
    """seis-xcorr correlate.rs `interpolate`: the offset of a cosine through the peak and its
    neighbours, else 0."""
    r = (ym + yp) / (2 * y0)
    if y0 > 0 and -1 < r < 1:
        w = np.arccos(r)
        return float(np.clip(-np.arctan2(ym - yp, 2 * y0 * np.sin(w)) / w, -0.5, 0.5))
    return 0.0


def wcc_chain(reference, current, *, seisnoise_taper=False, refine=True):
    """wcc.rs on windows, every lag searched: the delay (s) of each window's largest
    cross-correlation, its lag (samples) and the correlation at every lag. seis tapers half of each
    end (a Hann window); SeisNoise 85 % of each end, at most half, so that the middle sample is
    tapered twice (difference 5), and takes whole samples (difference 6)."""
    fraction = 0.85 if seisnoise_taper else 0.5
    r = tapered(detrended(reference), fraction, seisnoise_taper)
    c = tapered(detrended(current), fraction, seisnoise_taper)
    n = r.shape[-1]
    shifts = np.arange(-(n - 1), n)
    xc = np.stack([(c[..., max(t, 0):n + min(t, 0)] * r[..., max(-t, 0):n - max(t, 0)]).sum(-1)
                   for t in shifts], axis=-1)
    best = np.argmax(xc, axis=-1)
    delay = np.full(best.shape, np.nan)
    for i in np.ndindex(best.shape):
        row, b = xc[i], best[i]
        if row[b] > 0:
            offset = interpolated(row[b - 1], row[b], row[b + 1]) if refine and 0 < b < len(shifts) - 1 else 0.0
            delay[i] = (shifts[b] + offset) / FS
    return dict(delay=delay, lag=shifts[best], xc=xc)


# The windows of WCC and MWCS on each side: their first samples, and seis's lag of each, its centre
# (SeisDvv's is half a sample later: PORTING.md difference 3).
WINDOW = round(windows["window_length"] * FS)
FIRST = np.concatenate([np.arange(a, a + n - WINDOW + 1, round(windows["settings"]["window_step"] * FS))
                        for a, n in seisdvv.segments(801, FS, START, LAG_WINDOW, "both")])
WINDOW_LAG = START + FIRST / FS + (WINDOW - 1) / (2 * FS)


def windows_of(reference, stacks):
    """The reference's and the current traces' samples of each window."""
    first, n = FIRST, WINDOW
    return (np.stack([reference[s:s + n] for s in first]),
            np.stack([stacks[:, s:s + n] for s in first], axis=1))


seis_fits = measure(daily["seis"])
study_fits = pd.read_csv(OUT / "fits.csv")
assert np.array_equal(seis_fits.dvv.to_numpy(), study_fits.dvv.to_numpy(), equal_nan=True)
assert np.array_equal(seis_fits.status.to_numpy(), study_fits.status.to_numpy())
# The whole fit table, with 02_measure.py's weights, as it wrote it (fits.csv; the correlations
# themselves are not committed, so the fits stand for them).
_keys = ["date", "station", "pair"]
_weights = seis_fits.query('method == "stretching"')[_keys + ["cc"]].rename(columns={"cc": "weight_cc"})
assert seis_fits.merge(_weights, on=_keys, validate="m:1").to_csv(index=False) == (OUT / "fits.csv").read_text()
fits = seis_fits.set_index(["station", "pair", "method", "date"])
lag = START + np.arange(801) / FS
seg = seisdvv.segments(801, FS, START, LAG_WINDOW, "both")
samples = np.concatenate([np.arange(a, a + n) for a, n in seg])
t_max = np.abs(lag[samples]).max()
n_stretch = 2 * math.ceil(4 * band["max_dvv"] * band["frequency_max"] * t_max) + 1
step = 2 * band["max_dvv"] / (n_stretch - 1)
grid = np.linspace(-band["max_dvv"], band["max_dvv"], n_stretch)
rows, mwcs_rows, wcc_rows = [], [], []
for (station, pair, method, dates, stacks), out in seisdvv_run(daily["seis"]):
    reference = stacks.mean(axis=0)
    options = options_of(method, station, pair) | UNBOUNDED.get(method, {})
    test = methods[method][0](patch(reference[None]), patch(stacks), **lags, **options)
    if method != "stretching":
        assert np.allclose(WINDOW_LAG + 0.5 / FS, out["window_lag"][0], rtol=0, atol=1e-9)
        ref_w, cur_w = windows_of(reference, stacks)
    if method == "wcc":
        x = out["window_lag"][0]
        bound = 0.5 / FS * np.abs(x - x.mean()).sum() / ((x - x.mean()) ** 2).sum()
        # The switch experiment: seis's chain (every lag searched, as `test`), with whole samples
        # (difference 6), then with SeisNoise's taper too (difference 5).
        seis_chain = wcc_chain(ref_w, cur_w)
        whole = wcc_chain(ref_w, cur_w, refine=False)
        taper_chain = wcc_chain(ref_w, cur_w, seisnoise_taper=True, refine=False)
        study_bound = options_of(method, station, pair)["max_dvv"] * np.abs(WINDOW_LAG)
    if method == "mwcs":
        # The switch experiment: seis's chain (without its window selection, as `test`), with
        # SeisNoise's taper (difference 5), then with the phase unwrapped from 0 Hz too (13). The
        # other order (`unwrapped` in between) moves a few windows between the classes.
        seis_chain = mwcs_chain(ref_w, cur_w)
        taper_chain = mwcs_chain(ref_w, cur_w, seisnoise_taper=True)
        switched = mwcs_chain(ref_w, cur_w, seisnoise_taper=True, from_zero=True)
        unwrapped = mwcs_chain(ref_w, cur_w, from_zero=True)
        other_cycles = np.round((unwrapped["phase"][..., 0] - seis_chain["phase"][..., 0]) / (2 * np.pi))
        other_tie = (np.abs(switched["phase"] - unwrapped["phase"]) > np.pi).any(-1)
        # Unwrapping from 0 Hz adds the same whole number of cycles to every phase of the band,
        # which moves the delay (the slope of a weighted fit through zero) by exactly
        # 2 pi k sum(w omega) / sum(w omega^2). (An identity of the chain, not a check of it: both
        # phases unwrap the same raw phase with the same steps across the band.)
        cycles = np.round((switched["phase"][..., 0] - taper_chain["phase"][..., 0]) / (2 * np.pi))
        assert np.allclose(switched["phase"] - taper_chain["phase"], 2 * np.pi * cycles[..., None], rtol=0, atol=1e-9)
        w, omega = taper_chain["weight"], taper_chain["omega"]
        shift = 2 * np.pi * cycles * (w * omega).sum(-1) / (w * omega**2).sum(-1)
        # A near tie: the taper turns the band-unwrapped phase of some frequency by more than pi; a
        # flip when the turn is still about a cycle (`top_turn`, cycles) at the top of the band, so
        # that the taper changed which way the unwrapping steps there.
        turned = taper_chain["phase"] - seis_chain["phase"]
    for k, date in enumerate(dates):
        mine = fits.loc[(station, pair, method, date)]
        row = dict(station=station, pair=pair, method=method, date=date, status=int(mine.status),
                   dvv=mine.dvv, seisdvv_dvv=float(out["dvv"][k, 0]), experiment_dvv=float(test.dvv[k]),
                   experiment_status=int(test.status[k]))
        if method == "stretching":
            fine = finer(stacks[k], lag, samples, band["max_dvv"])
            row["seisdvv_cc"] = float(out["cc"][k, 0])
            # Where the grid's maximum is, in points from its nearer end (0: the end), and whether
            # SeisDvv's dv/v is a grid point: near the ends it moves the maximum inward before its
            # spline (PORTING.md difference 7).
            best = int(np.argmax([stretched_cc(reference, fine, lag, samples, e) for e in grid]))
            row["grid_maximum"] = float(grid[best])
            row["points_from_grid_end"] = min(best, n_stretch - 1 - best)
            row["seisdvv_on_grid"] = bool(np.abs(grid - row["seisdvv_dvv"]).min() <= 1e-9)
            if np.isfinite(mine.dvv) and np.isfinite(row["seisdvv_dvv"]):
                row["cc_recomputed"] = stretched_cc(reference, fine, lag, samples, mine.dvv)
                row["seisdvv_cc_recomputed"] = stretched_cc(reference, fine, lag, samples, row["seisdvv_dvv"])
            row["tolerance"] = step / 2
        elif method == "wcc":
            row["tolerance"] = bound
            row["delay_difference"] = float(np.abs(seis_chain["delay"][k] - out["delay"][k]).max())
            row["refit_seis"] = line_dvv(WINDOW_LAG, seis_chain["delay"][k])
            changed = whole["lag"][k] != taper_chain["lag"][k]
            row["peaks_changed"] = int(changed.sum())
            # SeisDvv's line, and the same line with seis's taper's peak at the windows whose
            # largest peak the taper changes.
            row["refit_seisdvv"] = line_dvv(x, out["delay"][k])
            row["refit_seisdvv_seis_taper_peaks"] = line_dvv(x, np.where(changed, whole["delay"][k], out["delay"][k]))
            for j in range(len(x)):
                xa, xb = whole["xc"][k, j], taper_chain["xc"][k, j]
                ia, ib = np.argmax(xa), np.argmax(xb)
                wcc_rows.append(dict(
                    station=station, pair=pair, date=date, window_lag=float(WINDOW_LAG[j]),
                    delay=float(seis_chain["delay"][k, j]), seisdvv_delay=float(out["delay"][k, j]),
                    seis_taper_lag=int(whole["lag"][k, j]), seisnoise_taper_lag=int(taper_chain["lag"][k, j]),
                    oracle_residual=float(taper_chain["delay"][k, j] - out["delay"][k, j]),
                    peak_changed=bool(changed[j]),
                    gap_seis_taper=float((xa[ia] - xa[ib]) / xa[ia]) if changed[j] else np.nan,
                    gap_seisnoise_taper=float((xb[ib] - xb[ia]) / xb[ib]) if changed[j] else np.nan,
                    study_bound=float(study_bound[j]) if changed[j] else np.nan))
        else:
            # Classes by the size of the difference: seis's oracle test expects delays to 1e-5 s;
            # a whole cycle moves a delay by at least 1 / frequency_max.
            d = np.abs(seis_chain["delay"][k] - out["delay"][k])
            about_a_cycle = d >= 1 / band["frequency_max"] - 1e-9
            row.update(windows=len(d), same_windows=int((d <= 1e-5).sum()),
                       cycle_windows=int(about_a_cycle.sum()),
                       windows_1e5_1e4=int(((d > 1e-5) & (d <= 1e-4)).sum()),
                       windows_1e4_1e3=int(((d > 1e-4) & (d <= 1e-3)).sum()),
                       windows_1e3_cycle=int(((d > 1e-3) & ~about_a_cycle).sum()),
                       largest_non_cycle_difference=float(d[~about_a_cycle].max()) if (~about_a_cycle).any() else np.nan,
                       delay_difference=float(d.max()),
                       smallest_cycle_difference=float(d[about_a_cycle].min()) if about_a_cycle.any() else np.nan,
                       windows_with_cycles=int((cycles[k] != 0).sum()))
            row["other_windows"] = row["windows"] - row["same_windows"] - row["cycle_windows"]
            # The experiment on the MWCS drop: seis's line through SeisDvv's delays (seis's errors as
            # weights), through SeisDvv's delays with seis's at the windows about a cycle off, and
            # through SeisDvv's delays and errors, with the errors of its cycle windows from their
            # phase without the cycle (SeisNoise's taper, seis's unwrapping).
            x, mine_delay, error = WINDOW_LAG, seis_chain["delay"][k], seis_chain["error"][k]
            row["refit_seis"] = mwcs_fit(x, mine_delay, error)
            row["refit_seisdvv_delays"] = mwcs_fit(x, out["delay"][k], error)
            row["refit_seisdvv_delays_seis_cycles"] = mwcs_fit(x, np.where(about_a_cycle, mine_delay, out["delay"][k]),
                                                               error)
            row["refit_seisdvv"] = mwcs_fit(x, out["delay"][k], out["delay_error"][k])
            row["refit_seisdvv_errors_without_cycles"] = mwcs_fit(
                x, out["delay"][k], np.where(cycles[k] != 0, taper_chain["error"][k], out["delay_error"][k]))
            row["tolerance"] = 1e-6
            for j in range(len(d)):
                big = np.abs(turned[k, j]) > np.pi
                q = int(np.argmax(big))
                mwcs_rows.append(dict(
                    station=station, pair=pair, date=date, window_lag=float(WINDOW_LAG[j]),
                    delay=float(seis_chain["delay"][k, j]), seisdvv_delay=float(out["delay"][k, j]),
                    delay_error=float(seis_chain["error"][k, j]), seisdvv_delay_error=float(out["delay_error"][k, j]),
                    about_a_cycle=bool(about_a_cycle[j]),
                    taper_part=float(taper_chain["delay"][k, j] - seis_chain["delay"][k, j]),
                    unwrap_part=float(switched["delay"][k, j] - taper_chain["delay"][k, j]),
                    oracle_residual=float(switched["delay"][k, j] - out["delay"][k, j]),
                    oracle_error_residual=float(switched["error"][k, j] / out["delay_error"][k, j] - 1),
                    cycles=int(cycles[k, j]), cycle_shift=float(shift[k, j]),
                    error_without_cycle=float(taper_chain["error"][k, j]) if cycles[k, j] else np.nan,
                    cycles_unwrapped_first=int(other_cycles[k, j]), near_tie_unwrapped_first=bool(other_tie[k, j]),
                    taper_part_unwrapped_first=float(switched["delay"][k, j] - unwrapped["delay"][k, j]),
                    near_tie=bool(big.any()),
                    top_turn=float(turned[k, j, -1] / (2 * np.pi)) if big.any() else np.nan,
                    flip=bool(np.round(turned[k, j, -1] / (2 * np.pi)) != 0) if big.any() else np.nan,
                    tie_magnitude=float(seis_chain["magnitude"][k, j, q] / seis_chain["magnitude"][k, j].max()) if big.any() else np.nan,
                    tie_coherence=float(seis_chain["bin_coherence"][k, j, q]) if big.any() else np.nan))
        rows.append(row)
measured = pd.DataFrame(rows)
measured["difference"] = (measured.dvv - measured.seisdvv_dvv).abs()
measured["experiment_difference"] = (measured.experiment_dvv - measured.seisdvv_dvv).abs()
measured.to_csv(OUT / "oracle_dvv.csv", index=False)
# Every window of every fit: what the switches give (s; residuals against each program's own delays,
# relative for errors), written to 9 significant digits.
mwcs_windows = pd.DataFrame(mwcs_rows)
mwcs_windows.to_csv(OUT / "oracle_mwcs_windows.csv", index=False, float_format="%.9g")
wcc_windows = pd.DataFrame(wcc_rows)
wcc_windows.to_csv(OUT / "oracle_wcc_windows.csv", index=False, float_format="%.9g")

# --- End to end: ObsPy's velocity, the same correlations, SeisDvv's dv/v ------------------------
def daily_of(fits):
    """02_measure.py's daily series: the mean dv/v (percent) of the pairs, weighted by the square
    of their stretching coefficient."""
    keys = ["date", "station", "pair"]
    weights = fits.query('method == "stretching"')[keys + ["cc"]].rename(columns={"cc": "weight_cc"})
    valid = fits.drop(columns="cc").merge(weights, on=keys, validate="m:1").dropna(subset=["dvv", "weight_cc"])
    return valid.groupby(["station", "method", "date"]).apply(
        lambda g: np.average(g.dvv*100, weights=g.weight_cc**2)).rename("percent").reset_index()


def metrics_of(series_table):
    """02_measure.py's metrics of each daily series."""
    rows = []
    for (sta, method), g in series_table.groupby(["station", "method"]):
        series = g.set_index("date").percent.sort_index()
        pre = series.loc[:"2019-07-03"]
        between = series["2019-07-05"]
        late = series.loc["2019-07-07":]
        rows.append(dict(station=sta, method=method, pre=pre.mean(), sigma=np.std(pre.to_numpy(), ddof=1),
                         between=between,
                         change=between-pre.mean(), minimum=late.min(), date=late.idxmin(),
                         drop=late.min()-between, last=late.index[-1], end=late.iloc[-1],
                         remaining=late.iloc[-1]-pre.mean(), rebound=late.iloc[-1]-late.min()))
    return pd.DataFrame(rows)


# The same code on seis's fits gives the study's metrics.
assert daily_of(seis_fits).to_csv(index=False) == (OUT / "daily.csv").read_text()
assert metrics_of(daily_of(seis_fits)).to_csv(index=False) == (OUT / "metrics.csv").read_text()
end = []
for (station, pair, method, dates, _), out in seisdvv_run(daily["obspy"]):
    for k, date in enumerate(dates):
        end.append(dict(station=station, pair=pair, method=method, date=date, dvv=float(out["dvv"][k, 0]),
                        cc=float(out["cc"][k, 0]) if method == "stretching" else np.nan))
end = pd.DataFrame(end)
oracle_daily = daily_of(end)
oracle_daily.to_csv(OUT / "oracle_daily.csv", index=False)
metrics = metrics_of(oracle_daily)
metrics.to_csv(OUT / "oracle_metrics.csv", index=False)
# seis with the settings of the experiments (no MWCS selection, every WCC lag), to separate those
# settings from the rest.
experiment_metrics = metrics_of(daily_of(measure(daily["seis"], UNBOUNDED)))
experiment_metrics.to_csv(OUT / "oracle_metrics_experiment.csv", index=False)
# The experiment on the stretching drop: SeisDvv's dv/v of each fit (on seis's correlations, which
# are ObsPy's: identical) combined with seis's weights and on seis's fits, and seis's dv/v with
# SeisDvv's weights. What is left is the dv/v of the fits (PORTING.md differences 7 and 16), and how much of
# that its handling of the grid's ends makes: the same with seis's dv/v at the fits whose grid maximum
# is the second or third point from an end.
keys = ["station", "pair", "method", "date"]
study_metrics_drop = pd.read_csv(OUT / "metrics.csv").set_index(["station", "method"])["drop"]
mixed = measured[measured.method == "stretching"].merge(seis_fits[keys + ["cc"]], on=keys)


def stretching_drop(dvv_column, weight_column, only_seis_fits=False, seis_near_grid_ends=False):
    t = mixed[np.isfinite(mixed.dvv)] if only_seis_fits else mixed
    dvv_ = t[dvv_column].where(t.points_from_grid_end >= 3, t.dvv) if seis_near_grid_ends else t[dvv_column]
    t = t.assign(dvv=dvv_, cc=t[weight_column])[keys + ["dvv", "cc", "status"]]
    m = metrics_of(daily_of(t))
    return {r.station: float(r["drop"]) for _, r in m.iterrows()}




def method_drop(method, column, weights="seis"):
    """The drop of each station with dv/v from `column` of the method's rows, weighted by seis's
    stretching coefficients or SeisDvv's."""
    m = measured[measured.method == method]
    w = mixed.assign(cc=mixed.cc if weights == "seis" else mixed.seisdvv_cc)
    t = pd.concat([w[keys + ["dvv", "cc"]], m.assign(dvv=m[column], cc=np.nan)[keys + ["dvv", "cc"]]],
                  ignore_index=True)
    out = metrics_of(daily_of(t)).query("method == @method")
    return {r.station: float(r["drop"]) for _, r in out.iterrows()}


def mwcs_drop(column):
    return method_drop("mwcs", column)


# From seis's MWCS drop to SeisDvv's, one thing at a time: without seis's window selection
# (difference 1), SeisDvv's delays at every window but those about a cycle off (those that agree
# to 1e-5 s and those in between), at those windows too (difference 13 and near ties), SeisDvv's
# errors as weights with
# those of its cycle windows from their phase without the cycle, and SeisDvv's own errors (its own
# line, which `refit_seisdvv` reproduces), and last its stretching coefficients as the pairs' weights.
mwcs_mix = dict(seis=mwcs_drop("dvv"), seis_without_selection=mwcs_drop("experiment_dvv"),
                seisdvv_delays_seis_cycles=mwcs_drop("refit_seisdvv_delays_seis_cycles"),
                seisdvv_delays=mwcs_drop("refit_seisdvv_delays"),
                seisdvv_errors_without_cycles=mwcs_drop("refit_seisdvv_errors_without_cycles"),
                seisdvv=mwcs_drop("seisdvv_dvv"),
                seisdvv_seisdvv_weights=method_drop("mwcs", "seisdvv_dvv", "seisdvv"))
# The WCC drop, crossed: seis's fits (with its search bound and searching every lag, as SeisDvv
# does) and SeisDvv's, each with seis's and SeisDvv's stretching coefficients as weights. SeisDvv
# has a coefficient where seis has none (the grid's ends, PORTING.md difference 7). And SeisDvv's
# fits with seis's taper's peaks at the two windows whose peaks SeisNoise's taper reverses.
wcc_mix = {f"{fit} fits, {w} weights": method_drop("wcc", column, w)
           for fit, column in (("seis", "dvv"), ("seis every lag", "experiment_dvv"), ("SeisDvv", "seisdvv_dvv"),
                               ("SeisDvv with seis's taper's peaks", "refit_seisdvv_seis_taper_peaks"))
           for w in ("seis", "seisdvv")}
# The same code with seis's fits and weights gives the study's drops.
for method, mix in (("wcc", wcc_mix["seis fits, seis weights"]), ("mwcs", mwcs_mix["seis"])):
    for station, value in mix.items():
        assert abs(value - study_metrics_drop[station, method]) <= 1e-12, (station, method)
stretching_mix = dict(seis=stretching_drop("dvv", "cc"), seisdvv=stretching_drop("seisdvv_dvv", "seisdvv_cc"),
                      seisdvv_dvv_seis_weights_and_fits=stretching_drop("seisdvv_dvv", "cc", True),
                      seisdvv_dvv_seis_weights_and_fits_seis_near_grid_ends=stretching_drop(
                          "seisdvv_dvv", "cc", True, True),
                      seis_dvv_seisdvv_weights=stretching_drop("dvv", "seisdvv_cc"),
                      seisdvv_on_seis_fits=stretching_drop("seisdvv_dvv", "seisdvv_cc", True))

# The study's acceptance (02_measure.py's rules) on the oracle's metrics.
scores = []
a = metrics.query('method == "stretching"').set_index("station")
b = metrics.query('method == "wcc"').set_index("station")
for sta, r in a.iterrows():
    scores.append((sta + " drop", -2.6 <= r["drop"] <= -0.2, r["drop"]))
    scores.append((sta + " detection", -r["drop"] / r.sigma > 3, -r["drop"] / r.sigma))
for sta, r in a.iterrows():
    scores.append((sta + " intershock departure", abs(r.change / r["drop"]) < .5, abs(r.change / r["drop"])))
for sta, r in a.iterrows():
    w = b.loc[sta, "drop"]
    scores.append((sta + " WCC sign", w * r["drop"] > 0, w))
    scores.append((sta + " WCC difference", abs(w - r["drop"]) <= .2, abs(w - r["drop"])))
r = a.loc["SRT"]
scores.append(("SRT recovery", -r.remaining / r.sigma > 1, -r.remaining / r.sigma))
study_scores = json.loads((OUT / "acceptance.json").read_text())
acceptance = [dict(criterion=name, oracle_observed=value, oracle_verdict="met" if ok else "missed",
                   observed=s["observed"], verdict=s["verdict"])
              for (name, ok, value), s in zip(scores, study_scores, strict=True)]
assert [x["criterion"] for x in acceptance] == [s["criterion"] for s in study_scores]
pd.DataFrame(acceptance).to_csv(OUT / "oracle_acceptance.csv", index=False)

# --- Tolerances, observed values and verdicts ---------------------------------------------------
study_metrics = pd.read_csv(OUT / "metrics.csv").set_index(["station", "method"])
both = metrics.set_index(["station", "method"]).join(study_metrics, rsuffix="_seis")
per_method = {}
for method, g in measured.groupby("method"):
    finite = g[np.isfinite(g.dvv) & np.isfinite(g.seisdvv_dvv)]
    compared = finite if method != "mwcs" else finite[finite.same_windows == finite.windows]
    exp = g[np.isfinite(g.experiment_dvv) & np.isfinite(g.seisdvv_dvv)]
    exp = exp if method != "mwcs" else exp[exp.same_windows == exp.windows]
    entry = dict(fits=len(g), seis_finite=int(np.isfinite(g.dvv).sum()), compared=len(compared),
                 within=int((compared.difference <= compared.tolerance + 1e-12).sum()),
                 identical=int((compared.difference == 0).sum()), worst=float(compared.difference.max()),
                 experiment_compared=len(exp),
                 experiment_within=int((exp.experiment_difference <= exp.tolerance + 1e-12).sum()),
                 experiment_worst=float(exp.experiment_difference.max()))
    if method == "stretching":
        ok = finite.dropna(subset=["cc_recomputed"])
        entry["tolerance"] = "half a grid step, " + str(step / 2)
        entry["grid_step"] = step
        entry["within_two_steps"] = int((compared.difference <= 2 * step + 1e-12).sum())
        # The two parts of difference 7: the spline between grid points, and the grid's ends, where the
        # maximum is the second or third point from an end and SeisDvv returns a grid point.
        at_end = compared.points_from_grid_end < 3
        beyond = compared.difference > compared.tolerance + 1e-12
        entry["grid_points"] = n_stretch
        entry["fits_near_grid_end"] = int(at_end.sum())
        entry["fits_near_grid_end_seisdvv_on_grid"] = int((at_end & compared.seisdvv_on_grid.astype(bool)).sum())
        entry["beyond_or_near_grid_end"] = [dict(r, steps=r["difference"] / step) for r in compared[beyond | at_end][
            ["station", "pair", "date", "dvv", "seisdvv_dvv", "grid_maximum", "points_from_grid_end",
             "seisdvv_on_grid", "difference"]].to_dict("records")]
        entry["beyond_near_grid_end"] = int((beyond & at_end).sum())
        entry["seis_cc_not_lower"] = int((ok.cc_recomputed >= ok.seisdvv_cc_recomputed - 1e-12).sum())
        entry["cc_compared"] = len(ok)
        entry["status"] = {str(k): int(v) for k, v in g.status.value_counts().items()}
        entry["seisdvv_finite_where_seis_not"] = int((~np.isfinite(g.dvv) & np.isfinite(g.seisdvv_dvv)).sum())
    elif method == "wcc":
        entry["tolerance"] = "the slope of half-sample delay changes, per fit"
        entry["study_bound_changed"] = int((g.dvv != g.experiment_dvv).sum())
        entry["experiment_delays_within_half_sample"] = int((g.delay_difference <= 0.5 / FS + 1e-9).sum())
        entry["experiment_delays_beyond_half_sample"] = g.loc[g.delay_difference > 0.5 / FS + 1e-9,
                                                              ["station", "pair", "date", "delay_difference",
                                                               "experiment_difference", "tolerance"]].to_dict("records")
        entry["experiment_beyond"] = g.loc[g.experiment_difference > g.tolerance + 1e-12,
                                           ["station", "pair", "date", "experiment_difference", "tolerance",
                                            "delay_difference"]].to_dict("records")
    else:
        entry["tolerance"] = 1e-6
        entry["windows"] = int(g.windows.sum())
        entry["same_windows"] = int(g.same_windows.sum())
        entry["cycle_windows"] = int(g.cycle_windows.sum())
        entry["other_windows"] = int(g.other_windows.sum())
        entry["smallest_cycle_difference"] = float(g.smallest_cycle_difference.min())
        entry["fits_with_cycle_windows"] = int((g.cycle_windows > 0).sum())
        for c in ("windows_1e5_1e4", "windows_1e4_1e3", "windows_1e3_cycle"):
            entry[c] = int(g[c].sum())
        entry["largest_non_cycle_difference"] = float(g.largest_non_cycle_difference.max())
        clean = exp_all = g[np.isfinite(g.experiment_dvv) & np.isfinite(g.seisdvv_dvv)]
        clean = exp_all[exp_all.cycle_windows == 0]
        entry["fits_without_cycle_windows"] = len(clean)
        entry["experiment_worst_without_cycle_windows"] = float(clean.experiment_difference.max()) if len(clean) else None
        entry["selection_changed"] = int((g.dvv != g.experiment_dvv).sum())
        # Over every fit and window, not only those of seis's oracle test.
        entry["all_fits_worst"] = float(finite.difference.max())
        entry["all_fits_experiment_worst"] = float(exp_all.experiment_difference.max())
        entry["largest_window_difference"] = float(g.delay_difference.max())
    per_method[method] = entry
# The switch experiment over every window. Its evidence is that the copies give SeisDvv's own
# delays and errors, and seis's dv/v; the parts of the two switches then add up to the difference by construction.
mw, ww = mwcs_windows, wcc_windows
# Every window compared: no residual may be missing, so that no maximum below skips one.
assert np.isfinite(mw[["delay", "delay_error", "oracle_residual", "oracle_error_residual",
                       "taper_part", "unwrap_part", "cycle_shift"]].to_numpy()).all()
assert np.isfinite(ww[["delay", "oracle_residual"]].to_numpy()).all()
cyc, tie = mw.cycles != 0, mw.near_tie
alone = ~cyc & ~tie
flips = mw.flip.eq(True)
cyc2, tie2 = mw.cycles_unwrapped_first != 0, mw.near_tie_unwrapped_first
over_error = mw.taper_part.abs() / mw.delay_error
size = np.select([(mw.seisdvv_delay - mw.delay).abs() <= 1e-5, mw.about_a_cycle], ["agree to 1e-5 s", "about a cycle"],
                 "between")
cause = np.select([cyc, tie], ["cycle", "near tie"], "taper alone")
changed = ww[ww.peak_changed]
wcc_fits = measured[measured.method == "wcc"]
mwcs_fits = measured[measured.method == "mwcs"]
seis_taper_peaks = (wcc_fits.experiment_dvv - wcc_fits.refit_seisdvv_seis_taper_peaks).abs()


def of(windows, values, statistic):
    """The statistic of ``values`` over a class of windows; None where the class is empty. (A NaN of a
    class with windows stays one, and stops the script when the summary is written.)"""
    return float(values[windows].agg(statistic)) if windows.any() else None


switch = dict(
    tolerance=SWITCH_TOLERANCE,
    mwcs=dict(
        windows=len(mw), 
        numpy_vs_seis_dvv=float((mwcs_fits.refit_seis - mwcs_fits.experiment_dvv).abs().max(skipna=False)),
        switched_vs_seisdvv=float(mw.oracle_residual.abs().max()),
        switched_vs_seisdvv_error_relative=float(mw.oracle_error_residual.abs().max()),
        cycle_shift_worst=float((mw.unwrap_part - mw.cycle_shift).abs().max()),
        # Bookkeeping, not evidence: SeisDvv's delay less seis's, less the two parts, at full precision
        # (the window table is written to nine digits). It is the two residuals' difference.
        decomposition_worst=float((mw.seisdvv_delay - mw.delay - mw.taper_part - mw.unwrap_part).abs().max()),
        cycle=dict(windows=int(cyc.sum()), plus_one=int((mw.cycles == 1).sum()), minus_one=int((mw.cycles == -1).sum()),
                   more=int((mw.cycles.abs() > 1).sum()), fits=int(mw[cyc].groupby(["station", "pair", "date"]).ngroups),
                   smallest=float(mw.unwrap_part[cyc].abs().min()), largest=float(mw.unwrap_part[cyc].abs().max()),
                   largest_taper_part=float(mw.taper_part[cyc & ~tie].abs().max()), near_ties=int((cyc & tie).sum()),
                   # SeisDvv's delay error over that of the same phase without the cycle: its weight
                   median_error_ratio=float((mw.seisdvv_delay_error / mw.error_without_cycle)[cyc].median()),
                   larger_errors=int((mw.seisdvv_delay_error > mw.error_without_cycle)[cyc].sum())),
        taper_alone=dict(windows=int(alone.sum()), beyond_1e5=int((mw.taper_part[alone].abs() > 1e-5).sum()),
                         largest=float(mw.taper_part[alone].abs().max()),
                         median_over_error=float(over_error[alone].median()),
                         largest_over_error=float(over_error[alone].max())),
        near_ties=dict(windows=int(tie.sum()), flips=int(flips.sum()),
                       smallest=of(tie, mw.taper_part.abs(), "min"), largest=of(tie, mw.taper_part.abs(), "max"),
                       smallest_magnitude=of(tie, mw.tie_magnitude, "min"),
                       largest_magnitude=of(tie, mw.tie_magnitude, "max"),
                       median_coherence=of(tie, mw.tie_coherence, "median"),
                       flip_turns=[of(flips, mw.top_turn.abs(), "min"), of(flips, mw.top_turn.abs(), "max")],
                       other_turns_largest=of(tie & ~flips, mw.top_turn.abs(), "max"),
                       flips_unwrap_part=of(flips & ~cyc, mw.unwrap_part.abs(), "max")),
        # The same classes with the unwrapping switched first, then the taper.
        unwrapped_first=dict(
            cycle=dict(windows=int(cyc2.sum()), plus_one=int((mw.cycles_unwrapped_first == 1).sum()),
                       minus_one=int((mw.cycles_unwrapped_first == -1).sum())),
            near_ties=dict(windows=int(tie2.sum()), with_a_cycle=int((cyc2 & tie2).sum())),
            taper_alone=dict(windows=int((~cyc2 & ~tie2).sum()),
                             largest=float(mw.taper_part_unwrapped_first[~cyc2 & ~tie2].abs().max())),
            windows_in_another_class=int(((cyc != cyc2) | (tie != tie2)).sum())),
        classes={f"{a}: {b}": int(n) for (a, b), n in pd.crosstab(size, cause).stack().items() if n},
        seisdvv_line_worst=float((mwcs_fits.refit_seisdvv - mwcs_fits.seisdvv_dvv).abs().max())),
    wcc=dict(
        windows=len(ww), numpy_vs_seis_dvv=float((wcc_fits.refit_seis - wcc_fits.experiment_dvv).abs().max(skipna=False)),
        switched_vs_seisdvv=float(ww.oracle_residual.abs().max()),
        same_peak=int((~ww.peak_changed).sum()),
        peaks_changed=[dict(r, lags_apart=abs(r["seis_taper_lag"] - r["seisnoise_taper_lag"]),
                            beyond_study_bound=abs(r["seisdvv_delay"]) > r["study_bound"] + 1 / FS)
                       for r in changed.to_dict("records")],
        seisdvv_line_worst=float((wcc_fits.refit_seisdvv - wcc_fits.seisdvv_dvv).abs().max()),
        experiment_within_with_seis_taper_peaks=int((seis_taper_peaks <= wcc_fits.tolerance + 1e-12).sum()),
        experiment_worst_with_seis_taper_peaks=float(seis_taper_peaks.max())),
)
assert switch["mwcs"]["seisdvv_line_worst"] <= 1e-12 and switch["wcc"]["seisdvv_line_worst"] <= 1e-12

RANK = ("identical", "agrees within tolerance", "agrees within random variation", "differs: documented deviation",
        "differs: seis defect", "differs: not explained")


def worst(**named):
    """The worst of the named verdicts, with the names of those that have it."""
    rank = {k: RANK.index(v.split(" (")[0]) for k, v in named.items()}
    low = max(rank.values())
    return RANK[low] + (f" ({', '.join(k for k, r in rank.items() if r == low)})" if low else "")


# Every fit's windows are in the window tables (the WCC windows are MWCS's, 26 per fit).
fit_keys = ["station", "pair", "date"]
mwcs_complete = mw.groupby(fit_keys).size().sort_index().equals(
    mwcs_fits.set_index(fit_keys).windows.astype("int64").sort_index())
wcc_complete = (ww.groupby(fit_keys).size().sort_index().equals(mw.groupby(fit_keys).size().sort_index())
                and ww.groupby(fit_keys).ngroups == len(wcc_fits))
# Bookkeeping that holds by construction, and so is asserted and no part of a verdict.
assert mwcs_complete and wcc_complete
assert switch["mwcs"]["decomposition_worst"] <= SWITCH_TOLERANCE and switch["mwcs"]["cycle_shift_worst"] <= 1e-12
wcc_explained = (switch["wcc"]["numpy_vs_seis_dvv"] <= SWITCH_TOLERANCE
                 and switch["wcc"]["switched_vs_seisdvv"] <= SWITCH_TOLERANCE
                 and switch["wcc"]["experiment_within_with_seis_taper_peaks"] == len(wcc_fits))
mwcs_explained = all(switch["mwcs"][k] <= SWITCH_TOLERANCE for k in (
    "numpy_vs_seis_dvv", "switched_vs_seisdvv", "switched_vs_seisdvv_error_relative"))
# The stretching fits seis does not measure must be those its PORTING.md difference 7 gives no value
# (status 4, the grid's end; 5, no positive coefficient).
st = per_method["stretching"]
stretching_explained = (st["seis_cc_not_lower"] == st["cc_compared"] == st["compared"] == st["seis_finite"]
                        and set(st["status"]) <= {"0", "4", "5"}
                        and st["fits"] - st["seis_finite"] == st["status"].get("4", 0) + st["status"].get("5", 0))
response_ok = float(response_rows.relative.max()) <= 1e-9
verdicts = dict(
    response=("identical" if (response_rows.identical == response_rows.samples).all() else
              "agrees within tolerance" if response_ok else "differs: not explained"),
    hours="identical" if (hours.used == hours.obspy_used).all() else "differs: not explained",
    correlations="identical" if float(correlation_rows.worst.max()) == 0 else "differs: not explained",
    stretching=("differs: documented deviation (the refinement between grid points and near the grid's ends, "
                "difference 7, and the reading between samples, 16; seis's coefficient not lower)" if stretching_explained
                else "differs: not explained (fits where seis's coefficient is lower, or unexplained gaps)"),
    wcc=("differs: documented deviation (seis's search bound, difference 14, sub-sample delays, 6, and "
         "SeisNoise's taper, 5, which reverses two near-equal peaks; every window reproduced by switching them)"
         if wcc_explained else "differs: not explained (windows the switches do not reproduce)"),
    mwcs=("differs: documented deviation (window selection, difference 1, unwrapping from 0 Hz, 13, and "
          "SeisNoise's taper, 5; every window reproduced by switching them)"
          if mwcs_explained else "differs: not explained (windows the switches do not reproduce)"),
)
verdicts["dvv"] = worst(stretching=verdicts["stretching"], wcc=verdicts["wcc"], mwcs=verdicts["mwcs"])
verdicts["end_to_end"] = worst(response=verdicts["response"], hours=verdicts["hours"],
                               correlations=verdicts["correlations"], dvv=verdicts["dvv"])
verdicts["summary"] = worst(**{k: v for k, v in verdicts.items() if k not in ("dvv", "end_to_end")})
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", dvv=f"SeisDvv.jl {seisdvv.SEISDVV_COMMIT} with SeisNoise.jl "
                                          f"{seisdvv.SEISNOISE_COMMIT}"),
    response=dict(tolerance=1e-9, channels=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum())),
    baseline=dict(fits_identical=True, daily_identical=True, metrics_identical=True),
    hours=dict(days=len(hours), same_hours_used=bool((hours.used == hours.obspy_used).all())),
    correlations=dict(days=len(correlation_rows), observed=float(correlation_rows.worst.max())),
    dvv=per_method,
    switch=switch,
    stretching_drop_experiment=stretching_mix,
    mwcs_drop_experiment=mwcs_mix,
    wcc_drop_experiment=wcc_mix,
    verdicts=verdicts,
    end_to_end=dict(
        metrics={f"{sta} {method}": dict(drop=float(r["drop"]), drop_seis=float(r["drop_seis"]),
                                         drop_seis_experiment=float(x["drop"]),
                                         sigma=float(r["sigma"]), sigma_seis=float(r["sigma_seis"]),
                                         sigma_seis_experiment=float(x["sigma"]))
                 for ((sta, method), r), (_, x) in zip(both.iterrows(),
                                                       experiment_metrics.set_index(["station", "method"]).loc[both.index].iterrows(),
                                                       strict=True)},
        acceptance_same=int(sum(x["oracle_verdict"] == x["verdict"] for x in acceptance)),
        acceptance=len(acceptance), oracle_met=int(sum(x["oracle_verdict"] == "met" for x in acceptance))),
    settings=dict(remove_response=dict(RESPONSE, water_level=60, zero_mean=True, taper=True),
                  dvv=dict(**lags, **band, **windows),
                  experiments={m: {k: str(v) for k, v in d.items()} for m, d in UNBOUNDED.items()}),
)
save("oracle_comparison", summary)
