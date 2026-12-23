# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Phase velocities by SeisLib, run by the Python that SEIS_DISPERSION_PYTHON names (REPRODUCE.md).

    run_seislib.py INPUT.npz OUTPUT.csv

INPUT holds `lags` (one row per pair, both sides of the correlation averaged, zero lag first, wrapped
around), `distance` (km), `periods` (s) and the reference curve. SeisLib compares the zeros of the
spectrum with those of a Bessel function, as the author does. All settings are SeisLib's own.
"""
import csv
import sys
import warnings

import numpy as np
from seislib.an import extract_dispcurve, velocity_filter

warnings.simplefilter("ignore")
given = np.load(sys.argv[1])
band = 1 / given["reference_periods"][[-1, 0]]
reference = np.column_stack([1 / given["reference_periods"], given["reference_velocities"]])[::-1]
with open(sys.argv[2], "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["pair", "period", "velocity"])
    for pair, lags, distance in zip(given["pairs"], given["lags"], given["distance"]):
        frequencies = np.fft.rfftfreq(lags.size, 1.0)
        spectrum = velocity_filter(frequencies, np.fft.rfft(lags), distance, cmin=1.5, cmax=4.5)
        try:
            _, curve = extract_dispcurve(frequencies, spectrum, distance, reference, freqmin=band[0],
                                         freqmax=band[1], cmin=1.5, cmax=4.5)
        except Exception as error:  # SeisLib gives no curve for this pair, as its own loop takes it
            print(pair, type(error).__name__)
            continue
        if len(curve) < 2:
            continue
        at = np.interp(1 / given["periods"], curve[:, 0], 1000 * curve[:, 1], left=np.nan, right=np.nan)
        out.writerows([pair, p, round(v, 2)] for p, v in zip(given["periods"], at) if np.isfinite(v))
