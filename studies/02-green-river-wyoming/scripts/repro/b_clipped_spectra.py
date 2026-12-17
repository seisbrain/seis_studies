# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""B3: seis.source fits clipped records without a warning.

The example source data, then the same stream with every trace clipped at 10 % of its peak (as the 12-bit UUSS
telemetry of 1995 and 2000 is, at |counts| ~1000 and ~2050). Mw and ML drop, and nothing warns."""
import warnings

import numpy as np
import seis.source as asrc
from seis import examples

data = examples.make_source(n_events=1, n_stations=6)


def run(stream):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sp = asrc.spectra(data.catalog, stream)
        p = asrc.source_parameters(asrc.fit_spectra(data.catalog, data.inventory, data.model, sp))
        ml = asrc.local_magnitudes(data.catalog, data.inventory, asrc.wood_anderson(stream))
    mag = [m.mag for m in ml[0].magnitudes if m.magnitude_type == "ML"]
    return round(float(p.mw.iloc[0]), 2), round(mag[-1], 2), [x.category.__name__ for x in w]


clipped = data.stream.copy()
for tr in clipped:
    lim = 0.1 * np.abs(tr.data).max()
    tr.data = np.clip(tr.data, -lim, lim)
print("original (Mw, ML, warnings):", run(data.stream))
print("clipped  (Mw, ML, warnings):", run(clipped))
