# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""From the traces of the original hspec96 to the records of an earthquake.

hspec96 gives the ground's displacement after a step of moment, for eight basic sources; `combine`
turns them into Z, R and T for a mechanism, and `velocity` into ground velocity for a source whose
moment grows as in Brune's model. `whole_space` is the exact displacement, to check both.
"""

import numpy as np

NAMES = ("ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD")


def moment_tensor(strike, dip, rake):
    """The unit double couple (Aki & Richards), axes north, east and down."""
    s, d, r = np.radians([strike, dip, rake])
    normal = np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])
    slip = np.array([np.cos(r) * np.cos(s) + np.cos(d) * np.sin(r) * np.sin(s),
                     np.cos(r) * np.sin(s) - np.cos(d) * np.sin(r) * np.cos(s), -np.sin(r) * np.sin(d)])
    return np.outer(slip, normal) + np.outer(normal, slip)


def combine(basis, tensor, azimuth):
    """Z (up), R (away) and T (clockwise), from `basis` (component of NAMES, time)."""
    a = np.radians(azimuth)
    b, m = dict(zip(NAMES, basis)), tensor
    ss = (m[0, 0] - m[1, 1]) / 2 * np.cos(2 * a) + m[0, 1] * np.sin(2 * a)
    ds = m[0, 2] * np.cos(a) + m[1, 2] * np.sin(a)
    ss_t = (m[0, 0] - m[1, 1]) / 2 * np.sin(2 * a) - m[0, 1] * np.cos(2 * a)
    ds_t = m[0, 2] * np.sin(a) - m[1, 2] * np.cos(a)
    dd = m[2, 2] / 2  # of a tensor without a change of volume
    return np.array([ss * b["ZSS"] + ds * b["ZDS"] + dd * b["ZDD"], ss * b["RSS"] + ds * b["RDS"] + dd * b["RDD"],
                     ss_t * b["TSS"] + ds_t * b["TDS"]])


def velocity(displacement, m0, fc, rate):
    """Ground velocity: the displacement after a step, convolved with the change of the moment
    rate (2 pi fc)² t exp(-2 pi fc t), whose spectrum is Brune's, 1 / (1 + (f / fc)²).

    Done with the spectrum, on the record continued to zero by a cosine, so that a high corner is
    not cut by the sampling."""
    n = displacement.shape[-1]
    fall = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n)))
    padded = np.concatenate([displacement, displacement[..., -1:] * fall, np.zeros_like(displacement[..., : n])], axis=-1)
    f = np.fft.rfftfreq(padded.shape[-1], 1 / rate)
    source = m0 * 2j * np.pi * f / (1 + 1j * f / fc) ** 2
    return np.fft.irfft(np.fft.rfft(padded) * source, padded.shape[-1])[..., :n]


def whole_space(tensor, places, vp, vs, density, times, moment):
    """The exact displacement (Aki & Richards 2002, eq. 4.29) at `places` (north, east, down from
    the source): (place, axis, time). `moment(t)` is the moment, whose rate is taken by steps."""
    dt = times[1] - times[0]
    out = np.zeros((len(places), 3, len(times)))
    for i, x in enumerate(np.asarray(places, float)):
        r = np.linalg.norm(x)
        g = x / r
        gmg, mg, trace = g @ tensor @ g, tensor @ g, np.trace(tensor)

        def rate(t):
            return (moment(t + dt / 200) - moment(t - dt / 200)) / (dt / 100)

        tau = np.linspace(r / vp, r / vs, 400)
        near = np.trapezoid(tau * moment(times[:, None] - tau), tau, axis=1)
        for k in range(3):
            c = 4 * np.pi * density
            out[i, k] = (
                (15 * g[k] * gmg - 3 * g[k] * trace - 6 * mg[k]) / (c * r**4) * near
                + (6 * g[k] * gmg - g[k] * trace - 2 * mg[k]) / (c * vp**2 * r**2) * moment(times - r / vp)
                - (6 * g[k] * gmg - g[k] * trace - 3 * mg[k]) / (c * vs**2 * r**2) * moment(times - r / vs)
                + g[k] * gmg / (c * vp**3 * r) * rate(times - r / vp)
                - (g[k] * gmg - mg[k]) / (c * vs**3 * r) * rate(times - r / vs))
    return out
