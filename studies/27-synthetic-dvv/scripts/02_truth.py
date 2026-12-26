# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth, from the waves alone.

1. All velocities 1 % higher: are the waves those of the ground as it is, on a stretched time axis?
   Writes results/stretched_axis.csv and stops the study if not.
2. A small change in the top 200 m: by how much does it delay the clean correlations, by lapse time
   and frequency, in the bands that the user's filter gives? Beside it the change of the speed of
   surface waves that srfdis96 of CPS gives.
   Writes results/layer_truth.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfreqz

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402  (its lags and bands)
import noise  # noqa: E402
import waves  # noqa: E402
from seis.test.reference import surface as cps  # noqa: E402  (runs the original, computes nothing itself)

RESULTS = Path(__file__).resolve().parents[1] / "results"
BANDS = (measuring.BROAD, *measuring.OCTAVES)
WINDOWS = (measuring.LAGS, *measuring.HALVES)
RATE = case.WAVES["rate"]


def passed(n, low, high):
    """What the user's `pass_filter` leaves of each frequency of `n` samples, by scipy: a Butterworth filter
    of 4 corners, forward and back. The truth of the layer depends on it."""
    return np.abs(sosfreqz(butter(4, (low, high), "bandpass", fs=RATE, output="sos"), np.fft.rfftfreq(n, 1 / RATE), fs=RATE)[1]) ** 2


def filtered(x, low, high):
    n = 2 * x.shape[-1]
    return np.fft.irfft(np.fft.rfft(x, n) * passed(n, low, high), n)[..., :x.shape[-1]]


def stretched_axis():
    station = next(iter(case.STATIONS))
    as_is, faster = np.load(waves.path(station)), np.load(waves.path(station, 0.0, 0.01))
    n = as_is.shape[1]
    padded = noise.stretched(np.concatenate([as_is, np.zeros_like(as_is)], 1), 0.01)[:, :n]
    lag = np.arange(n) / RATE
    rows = []
    for low, high in BANDS:
        a, b, c = (filtered(x, low, high) for x in (padded, faster, as_is))
        late = (lag >= measuring.LAGS[0]) & (lag <= measuring.LAGS[1])
        cc = [np.sum(x[:, late] * b[:, late], 1) / np.sqrt(np.sum(x[:, late] ** 2, 1) * np.sum(b[:, late] ** 2, 1)) for x in (a, c)]
        # what is left of the change: the waves of the two on the stretched axis, as a delay
        d, v = b - a, waves.slope(a, RATE) * lag
        left = np.sum((d * v)[:, late]) / np.sum(v[:, late] ** 2)
        rows.append(dict(frequency_min=low, frequency_max=high, places=len(a), alike_median=np.median(cc[0]), alike_least=cc[0].min(),
                         alike_unstretched=np.median(cc[1]), left_percent=100 * left))
    table = pd.DataFrame(rows)
    table.round(6).to_csv(RESULTS / "stretched_axis.csv", index=False)
    print(table.round(5).to_string(index=False))
    if (table.alike_median < 0.99).any() or (table.left_percent.abs() > 0.01).any():
        sys.exit("a change everywhere is not a stretched axis: no use in going on")


def surface_waves(low, high):
    """How much slower surface waves get, as a part of the change in the top layer (srfdis96)."""
    g = case.GROUND
    depth = np.arange(round(g["depth"] / g["element"])) * g["element"]
    vs = np.minimum(g["top"] + g["rise"] * (depth + g["element"] / 2), g["fastest"])
    periods = 1 / np.linspace(high, low, 13)
    speed = {}
    for change in (0.0, case.LAYER):
        now = vs * np.where(depth == 0, 1 + change, 1.0)
        layers = pd.DataFrame(dict(depth_min=depth, vp=now * g["vp_over_vs"], vs=now, density=g["density"]))
        speed[change] = cps.dispersion(layers, periods, n_modes=1, velocity_step=0.25).sort_values("period").velocity.to_numpy()
    return np.mean(speed[case.LAYER] / speed[0.0] - 1) / case.LAYER


def layer():
    as_is, changed = noise.correlations(), noise.correlations(case.SMALL)
    n = as_is.shape[-1]
    lag = np.fft.fftfreq(n, 1 / n) / RATE
    rows = []
    for low, high in BANDS:
        shape = passed(n, low, high)
        a, b = (np.fft.irfft(np.fft.rfft(x) * shape, n) for x in (as_is, changed))
        for first, last in WINDOWS:
            use = (np.abs(lag) >= first) & (np.abs(lag) <= last)
            for i, one in enumerate(noise.NAMES):
                for j in range(i + 1, len(noise.NAMES)):
                    # b(t) = a(t (1 + e)): the e that fits best, for a small one
                    v = waves.slope(a[i, j], RATE) * lag
                    e = np.sum(((b - a)[i, j] * v)[use]) / np.sum(v[use] ** 2)
                    rows.append(dict(event=one + noise.NAMES[j], frequency_min=low, frequency_max=high, lag_from=first, lag_to=last, part=e / case.SMALL))
    table = pd.DataFrame(rows)
    speed = {band: surface_waves(*band) for band in BANDS}
    table["surface_waves"] = [speed[band] for band in zip(table.frequency_min, table.frequency_max)]
    table.round(4).to_csv(RESULTS / "layer_truth.csv", index=False)
    print(table.groupby(["frequency_min", "frequency_max", "lag_from", "lag_to"])[["part", "surface_waves"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    stretched_axis()
    layer()
