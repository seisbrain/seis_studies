# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The same inversion as plain least squares in NumPy, to check seis's and to change one thing at a time."""
import numpy as np
from case import BAND, RATE, WINDOW
from scipy.signal import butter, sosfilt, sosfiltfilt

n = round(WINDOW * RATE)
edges = [BAND["frequency_min"], BAND["frequency_max"]]
ONCE = butter(4, edges, "band", fs=RATE, output="sos")  # as seis: forward only
TWICE = butter(2, edges, "band", fs=RATE, output="sos")  # the paper's "4-pole acausal": forward and back


def filtered(velocity, kind, before=0, precision=np.float64):
    """Displacement in the band from the sample `before` on, of traces with that many before the origin time."""
    if kind == "seis":  # filtered from rest at the origin time, without the offset of the window before it
        offset = np.median(velocity[..., before - n : before], axis=-1, keepdims=True) if before else 0
        x = (velocity[..., before:] - offset).astype(precision)
        return np.cumsum(sosfilt(ONCE.astype(precision), x), axis=-1)[..., :n] / RATE
    moved = np.cumsum(velocity - (velocity.mean(axis=-1, keepdims=True) if before else 0), axis=-1) / RATE
    return sosfiltfilt(TWICE, moved, padlen=0)[..., before : before + n]


def least_squares(data, green_functions, free, shifts=range(-round(10 * RATE), round(10 * RATE) + 1)):
    """The best of the time shifts (samples; seis's search): share explained (%), shift (s) and tensor."""
    g, n = np.einsum("ke,scet->ksct", free, green_functions), data.shape[-1]
    best = (-np.inf,)
    for shift in shifts:
        moved = np.zeros_like(g)
        moved[..., max(shift, 0) : n + min(shift, 0)] = g[..., max(-shift, 0) : n - max(shift, 0)]
        a = moved.reshape(len(free), -1).T
        size = np.abs(a).max()  # about 1e-20
        x = np.linalg.lstsq(a / size, data.ravel(), rcond=None)[0] / size
        fit = 100 * (1 - ((data.ravel() - a @ x) ** 2).sum() / (data**2).sum())
        best = max(best, (fit, shift / RATE, x @ free), key=lambda b: b[0])
    return best
