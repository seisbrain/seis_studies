# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Why the defaults lose the short waves: the same picks on the first 30 m of the line alone, and
how strong the waves of 30 to 45 Hz still are at its far end.

results/near_and_far.csv: the shortest wave of the fundamental mode, median and best over the
shots, by line and normalisation. results/far_end.csv: the last 24 m against the first 20 m.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import records  # noqa: E402

three = importlib.import_module("03_curves")
RESULTS = Path(__file__).resolve().parents[1] / "results"
BAND = (30.0, 45.0)  # Hz


def strength(data, step):
    """The root mean square of each channel in the band, per sample."""
    f = np.fft.rfftfreq(data.shape[1], step)
    x = np.abs(np.fft.rfft(data - data.mean(axis=1, keepdims=True), axis=1))[:, (f > BAND[0]) & (f < BAND[1])]
    return np.sqrt((x**2).sum(axis=1)) / data.shape[1]


def main():
    picks, ends = [], []
    for array in case.ARRAYS:
        for source, offset in case.shots():
            patch = records.shot(array, source, offset)
            for metres in (30.0, case.LINE):
                part = patch.select(distance=(None, metres + 0.1))
                for way in ("guided", three.BEST):
                    curve = three.picked(three.image_of(part, way), way, array)[0][0]
                    picks.append(dict(array=array, metres=metres, normalize="None" if "amplitudes" in way else "phase",
                                      shortest=(curve.velocity * curve.period).min()))
            x, data, step = records.read(records.path(array, source, offset))
            trigger = round(1 / step)
            signal, noise = strength(data[:, trigger:], step), strength(data[:, : trigger - 100], step)
            near, far = x < 20, (x > 70) & (x <= case.LINE + 0.1)
            ends.append(dict(array=array, source=source, offset=offset, far_to_near_percent=100 * signal[far].mean() / signal[near].mean(),
                             far_signal_to_noise=(signal[far] / noise[far]).mean()))
    picks = pd.DataFrame(picks).groupby(["array", "metres", "normalize"], sort=False).shortest.agg(shots="count", median="median", best="min").reset_index()
    picks.round(2).to_csv(RESULTS / "near_and_far.csv", index=False)
    ends = pd.DataFrame(ends).round(1)
    ends.to_csv(RESULTS / "far_end.csv", index=False)
    print(picks.round(2).to_string(index=False), ends.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
