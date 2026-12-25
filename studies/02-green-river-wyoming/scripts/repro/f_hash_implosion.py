# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How HASH behaves for an implosive (all-dilatational) source with full focal-sphere coverage."""

import json
import warnings

import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
from seis import core, examples

ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model).catalog
out = {}
for mode in ("double couple (example)", "implosion: every P polarity negative"):
    cat = core.to_catalog(located)
    if mode.startswith("implosion"):
        for ev in cat:
            for p in ev.picks:
                if p.phase_hint == "P":
                    p.polarity = "negative"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = hash.focal_mechanisms(cat, ex.inventory, ex.model).catalog
    fm = core.to_tables(res).focal_mechanisms.query("preferred")
    print(mode)
    print(
        "  mechanisms:",
        len(fm),
        "quality:",
        fm.quality.value_counts().to_dict(),
        "misfit median:",
        round(float(fm.misfit.median()), 2) if len(fm) else None,
        "P plunge median:",
        round(float(fm.p_plunge.median()), 1) if len(fm) else None,
    )
    for x in w:
        print("  ", x.category.__name__, str(x.message)[:200])
    out[mode] = dict(
        mechanisms=len(fm),
        grades=fm.quality.value_counts().sort_index().to_dict(),
        warnings={x.category.__name__: str(x.message)[:200] for x in w},
    )
with open("results/hash_implosion.json", "w") as f:
    f.write(json.dumps(out, indent=1) + "\n")
