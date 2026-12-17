# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""HASH mechanisms come without P, T and N axes (table columns all NaN, ObsPy principal_axes None)."""
import seis.locate.hypoinverse as hypo
import seis.source.hash as ahash
from seis import core, examples

ex = examples.load()
loc = hypo.locate(ex.catalog, ex.inventory, ex.model)
cat = ahash.focal_mechanisms(loc, ex.inventory, ex.model)
fm = cat[0].preferred_focal_mechanism()
print("nodal planes:", fm.nodal_planes.nodal_plane_1)
print("principal_axes:", fm.principal_axes)
fms = core.to_tables(cat).focal_mechanisms
print(fms[["t_azimuth", "t_plunge", "p_azimuth", "p_plunge"]].isna().all().to_dict())
