# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Check for the obsolete pick-weight warning on input and located catalogs."""

import warnings
import seis.locate.hypoinverse as hypo
import seis.locate.hypodd as hdd
from seis import core, examples

ex = examples.load()
cat = core.to_obspy(ex.catalog)
for e in cat:
    for p in e.picks:
        p.time_errors.uncertainty = 0.15  # as SCSN picks have (0.03-0.5 s)
located = hypo.locate(cat, ex.inventory, ex.model)
for c, label in ((cat, "input catalog"), (located, "after hypo.locate")):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        hdd.ph2dt_differential_times(c, ex.inventory)
    print(label, "warnings", len(w))
    for x in w:
        print(f"{label}: {type(x.message).__name__}: {x.message}")
