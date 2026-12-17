# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""GrowClust's TravelTimeWarning reports depths in km although every seis unit is m."""
import warnings
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
from seis import examples, locate, core
ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
t = core.to_tables(located)
o = t.origins
o.loc[o.preferred, "depth"] = o.loc[o.preferred, "depth"].where(o.loc[o.preferred, "depth"].index != o[o.preferred].index[0], -400.0)
t = core.EventTables(events=t.events, origins=o, picks=t.picks, arrivals=t.arrivals)
dt = locate.catalog_differential_times(t)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    grow.relocate(t, ex.inventory, ex.model, differential_times=dt)
for x in w:
    print(type(x.message).__name__, x.message)
