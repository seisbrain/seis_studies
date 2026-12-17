# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""ph2dt warns about a rule change on every pick of a catalog whose picks carry uncertainties."""
import warnings
import seis.locate.hypoinverse as hypo
import seis.locate.hypodd as hdd
from seis import examples
ex = examples.load()
cat = ex.catalog.copy()
for e in cat:
    for p in e.picks:
        p.time_errors.uncertainty = 0.15  # as SCSN picks have (0.03-0.5 s)
located = hypo.locate(cat, ex.inventory, ex.model)
for c, label in ((cat, "input catalog"), (located, "after hypo.locate")):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        hdd.catalog_differential_times(c, ex.inventory, ex.model)
    for x in w:
        print(f"{label}: {type(x.message).__name__}: {x.message}")
