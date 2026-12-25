# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user does with the records, as seis's guides have it. No truth in here.

    correlated(records, start, whiten)      the stack of a day: a patch, one row for each pair
    stacked(days)                           the reference: the mean of several such stacks
    as_patch(correlations)                  correlations from elsewhere, in the same form
    finer(patch)                            a stack interpolated to 100 samples a second
    measured(reference, days, band, lags)   dv/v of every day and pair with the four methods

What a guide leaves open is chosen here, once for all cases. Only LAGS was changed after a first run: they began at 10 s.
"""

import re
import warnings

import numpy as np
import pandas as pd

import case
import seis
import seis.waveform as wf
from seis import dvv
from seis.warnings import RiskySettingWarning

NAMES = [f"XX.{s}..HHZ" for s in case.STATIONS]
PAIRS = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
MAX_LAG = 70.0
BROAD = (0.5, 2.0)  # Hz: the band of the guide's own example
OCTAVES = ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0))
LAGS = (15.0, 50.0)  # s: after the direct waves of the farthest pair, and to where the noise begins
HALVES = ((15.0, 30.0), (30.0, 50.0))  # early and late lags
TOO_EARLY = (10.0, 50.0)  # with the end of the farthest pair's direct wave in it
WINDOW = 10.0  # s, for mwcs and wcc, as in the guide
METHODS = ("stretching", "mwcs", "wcc", "dtw")


def correlated(records, start, whiten=True):
    """`records`: an array (station, sample) of a day."""
    patch = seis.Patch.from_timeseries(records, start=start, step=1 / case.WAVES["rate"], channel=NAMES)
    windows = wf.reject_windows(seis.spool(patch).chunk(time=1800, align=True))
    windows = windows.detrend("time").taper(time=0.05)
    if whiten:
        windows = windows.whiten(smooth_size=0.05, time=(0.4, 0.5, 4.0, 5.0))
    else:
        windows = windows.pass_filter(time=(0.4, 5.0))
    lags = windows.normalize("time", norm="bit").correlate(seed_id=None, max_lag=MAX_LAG)
    return wf.stack(lags)[0].load()


def stacked(days):
    return wf.stack(seis.spool(days))[0].load()


def one_pair(patch, pair):
    return patch.select(source_seed_id=pair[0], seed_id=pair[1])


def as_patch(correlations):
    """(station, station, lag), the lags in the order of numpy's FFT, as `correlate` gives them."""
    rate = case.WAVES["rate"]
    most = round(MAX_LAG * rate)
    data = np.concatenate([correlations[..., -most:], correlations[..., :most + 1]], -1).transpose(1, 2, 0)
    lag = np.round(np.arange(-most, most + 1) / rate * 1e9).astype("m8[ns]")
    coords = dict(seed_id=NAMES, lag_time=lag, source_seed_id=NAMES)
    return seis.Patch(data, coords, ("seed_id", "lag_time", "source_seed_id"))


def safe_dvv(reference, lags):
    """The largest `max_dvv` for `wcc`, which its warning names."""
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        dvv.wcc(reference, reference, lag_min=lags[0], lag_max=lags[1], window_length=WINDOW, max_dvv=0.1)
    said = next(str(w.message) for w in given if issubclass(w.category, RiskySettingWarning))
    return float(re.search(r"; max_dvv=([\d.e-]+) keeps", said).group(1))


def finer(patch):
    """A stack with 100 samples a second in place of 20."""
    lag = np.arange(-round(100 * (MAX_LAG - 5)), round(100 * (MAX_LAG - 5)) + 1) * np.timedelta64(10_000_000, "ns")
    return patch.interpolate(lag_time=lag, method="lanczos")


def measured(reference, days, band=BROAD, lags=LAGS, methods=METHODS):
    """dv/v of each of `days` against `reference`: a row for each day, pair and method.

    `max_dvv` is the default, as the user doesn't know how large the change is; `wcc` has none and
    gets the largest that its own warning calls safe.
    """
    low, high = band
    reference = reference.pass_filter(lag_time=band)
    days = [p.pass_filter(lag_time=band) for p in days]
    rows = []
    for pair in PAIRS:
        r, current = one_pair(reference, pair), seis.spool([one_pair(p, pair) for p in days])
        safe = safe_dvv(r, lags) if "wcc" in methods else None
        coda, in_band = dict(lag_min=lags[0], lag_max=lags[1]), dict(frequency_min=low, frequency_max=high)
        calls = dict(
            stretching=lambda: dvv.stretching(r, current, **coda, **in_band),
            mwcs=lambda: dvv.mwcs(r, current, window_length=WINDOW, **coda, **in_band),
            wcc=lambda: dvv.wcc(r, current, window_length=WINDOW, max_dvv=safe, **coda).assign(max_dvv=safe),
            dtw=lambda: dvv.dtw(r, current, **coda))
        for method in methods:
            t = calls[method]()
            rows.append(t.assign(method=method, event=f"{pair[0][3]}{pair[1][3]}"))
    keep = ["event", "method", "patch", "dvv", "dvv_uncertainty", "cc", "coherence", "n_windows", "status", "max_dvv"]
    return pd.concat(rows, ignore_index=True).reindex(columns=keep)
