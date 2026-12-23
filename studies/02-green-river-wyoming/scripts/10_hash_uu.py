# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""HASH (seis) on the UUSS polarities, events at the trona level (Hypoinverse with station terms, depth fixed)."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import seis.source.hash as hash
from seis import source
from common import OUT, load_inventory, load_tables, uuss_model
from seis import core

tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
model = uuss_model(datum=1990.0)
KW = dict(
    max_azimuthal_gap=180.0,
    max_takeoff_gap=90.0,
    max_station_distance=300000.0,
    min_observations=6,
)
out = {}
caught = []
for name in ("fixed_terms", "free_terms"):
    cat = hyp["catalogs"][name]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = hash.focal_mechanisms(cat, inv, model, **KW)
        inputs = hash.focal_mechanism_inputs(
            cat, inv, model, max_station_distance=KW["max_station_distance"]
        )
    caught += [(x.category.__name__, str(x.message)[:300]) for x in w]
    fm = core.to_tables(res).focal_mechanisms
    fm = fm[fm.preferred].copy()
    fm["comcat_id"] = fm.event_id.map(cid)
    out[name] = fm
    print(name, len(fm), fm.quality.value_counts().to_dict())
cols = [
    "comcat_id",
    "strike_1",
    "dip_1",
    "rake_1",
    "p_azimuth",
    "p_plunge",
    "t_azimuth",
    "t_plunge",
    "quality",
    "station_polarity_count",
    "misfit",
    "probability",
    "n_acceptable",
]
print(out["fixed_terms"][cols].round(1).to_string())
# polarity input: takeoff range of the rays HASH used
tk = inputs["takeoff"] if "takeoff" in inputs else None
summ = {
    "n_mech": {k: len(v) for k, v in out.items()},
    "quality": {k: v.quality.value_counts().to_dict() for k, v in out.items()},
    "p_plunge_median": {k: float(v.p_plunge.median()) for k, v in out.items()},
    "kagan_fixed_vs_free_median": float(
        np.median(
            source.kagan_angle(
                *[
                    out["fixed_terms"]
                    .set_index("event_id")
                    .loc[out["free_terms"].event_id.values, c]
                    .values
                    for c in ("strike_1", "dip_1", "rake_1")
                ],
                *[out["free_terms"][c].values for c in ("strike_1", "dip_1", "rake_1")],
            )
        )
    )
    if set(out["free_terms"].event_id) <= set(out["fixed_terms"].event_id)
    else None,
    "warnings": sorted(set(caught)),
}
if tk is not None:
    summ["takeoff_deg_p5_50_95"] = (
        np.percentile(np.asarray(tk), [5, 50, 95]).round(1).tolist()
    )
pickle.dump(out, open(OUT / "hash_uu.pkl", "wb"))
(OUT / "hash_uu.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))
