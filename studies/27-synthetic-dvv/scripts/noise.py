# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of the four stations: noise from all places at once, of a day.

    correlations(top)             the true correlations of the stations, with equal frequencies
    stretched(true, change)       the same after a change of all velocities
    day(true, fall, *key)         the records of one day: (station, sample)

Each place sends out noise of its own, day and night. Many such sources make Gaussian noise, whose
spectra and cross-spectra are all there is to know about it. So a day is drawn from these, which is
the same as adding up the noise of all places.
"""

import numpy as np
from scipy.interpolate import CubicSpline

import case
import waves

W, N = case.WAVES, case.NOISE
NAMES = list(case.STATIONS)
PERIOD = 2 * W["length"]  # s, of the true correlations: lags to both sides


def strengths():
    """How strong the noise from each place is: its power."""
    rng = np.random.default_rng([case.SEED, 1])
    power = np.exp(2 * N["spread"] * rng.normal(size=len(W["sources"])))
    near = np.min([np.abs(W["sources"] - x) for x in case.STATIONS.values()], axis=0) < N["nearest"]
    return np.where(near, 0.0, power)


def correlations(top=0.0):
    """(station, station, lag): the sum over all places, each with the same power at all frequencies
    of `band`. Lags in the order of numpy's FFT; positive where the second station is later."""
    spectra = np.array([np.fft.rfft(np.load(waves.path(s, top)), round(PERIOD * W["rate"])) for s in NAMES])
    c = np.einsum("p,ipf,jpf->ijf", strengths(), spectra.conj(), spectra, optimize=True)
    c = np.fft.irfft(c, round(PERIOD * W["rate"]))
    return c / np.median([c[i, i, 0] for i in range(len(NAMES))])


def stretched(true, change):
    """All velocities `change` higher: every wave comes earlier, as if the lags were stretched."""
    if change == 0:
        return true
    finer = 8
    n = true.shape[-1]
    fine = np.fft.irfft(np.fft.rfft(true), finer * n) * finer  # with no frequency near Nyquist's
    fine = np.fft.fftshift(fine, -1)
    lag = (np.arange(finer * n) / finer - n // 2)
    want = np.arange(n) - n // 2
    return np.fft.ifftshift(CubicSpline(lag, fine, axis=-1)(np.clip(want * (1 + change), lag[0], lag[-1])), -1)


def day(true, fall, *key, hours=None):
    """The records (station, sample) of a day whose sources have a power of frequency ** -`fall`."""
    rng = np.random.default_rng([case.SEED, 2, *key])
    n = round((hours or N["hours"]) * 3600 * W["rate"])
    f = np.fft.rfftfreq(n, 1 / W["rate"])
    use = (f > W["band"][0]) & (f < W["band"][3])
    k, m = len(NAMES), true.shape[-1]
    half = m // 2
    cross = np.zeros((k, k, use.sum()), "complex64")  # of i and j: the mean of i times the conjugate of j
    for i in range(k):
        for j in range(i, k):
            c = np.zeros(n)
            c[:half], c[-half:] = true[i, j, :half], true[i, j, -half:]
            cross[j, i] = np.fft.rfft(c)[use]
            cross[i, j] = cross[j, i].conj()
    own = N["own"] * np.median([cross[i, i].real.mean() for i in range(k)])
    shape = f[use] ** (-fall / 2)
    spectra = np.zeros((k, len(f)), "complex64")
    places = np.flatnonzero(use)
    for part in np.array_split(np.arange(len(places)), 16):  # to spare memory
        root = np.linalg.cholesky(np.moveaxis(cross[:, :, part], 2, 0).astype(complex) + own * np.eye(k))
        z = rng.normal(size=(len(part), k, 2)) @ [1, 1j]
        spectra[:, places[part]] = np.einsum("fij,fj->if", root, z) * shape[part]
    out = np.fft.irfft(spectra, n)
    return (out / out.std()).astype("float32")
