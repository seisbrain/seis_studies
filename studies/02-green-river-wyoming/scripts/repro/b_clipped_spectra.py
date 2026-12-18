# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Recheck B3 on synthetic clipped traces.

The example source data, then the same stream with every trace clipped at 10 % of its peak (as the 12-bit UUSS
telemetry of 1995 and 2000 is, at |counts| ~1000 and ~2050). Previously Mw and ML dropped without warning."""

import warnings

import numpy as np
from seis import source
from seis import examples

data = examples.make_source(n_events=1, n_stations=6)


def run(stream):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sp = source.spectra(data.catalog, stream)
        p = source.source_parameters(
            source.fit_spectra(data.catalog, data.inventory, data.model, sp)
        )
        ml = source.local_magnitudes(
            data.catalog, data.inventory, source.wood_anderson(stream)
        )
    mag = [m.mag for m in ml[0].magnitudes if m.magnitude_type == "ML"]
    return (
        (round(float(p.mw.iloc[0]), 2) if len(p) else None),
        (round(mag[-1], 2) if mag else None),
        [x.category.__name__ for x in w],
    )


import seis

traces = []
for tr in data.stream:
    lim = 0.1 * np.abs(tr.data).max()
    traces.append(seis.Trace(data=np.clip(tr.data, -lim, lim), header=tr.stats))
print("original:", run(data.stream))
print("clipped:", run(seis.Stream(traces)))
