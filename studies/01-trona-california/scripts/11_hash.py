# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""HASH focal mechanisms from the SCSN P polarities, compared with the SCSN mechanisms.
Usage: 11_hash.py <tables name> <label>   (e.g. tables_grow scsn)"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import json, time, warnings
import numpy as np, pandas as pd
import seis.source.hash as ahash
from seis import core
from common import *

name, label = (sys.argv[1:3] if len(sys.argv) > 2 else ("tables_hypo", "scsn"))
t = load_tables(name); inv = inventory(); model = hk_model()
# Gaps relaxed from HASH's 90/60 deg: most SCSN-mechanism events here have takeoff gaps
# of 45-65 deg in the layered model; the quality grade (A-D) carries the difference.
HASH_KW = dict(max_azimuthal_gap=120.0, max_takeoff_gap=90.0)
pol = t.picks[t.picks.phase_hint == "P"].polarity.isin(["positive", "negative"])
npol = t.picks[t.picks.phase_hint == "P"][pol].groupby("event_id").size()
print(f"events with >= 8 P polarities: {(npol >= 8).sum()}")
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = ahash.focal_mechanisms(t, inv, model, **HASH_KW)
print(f"HASH: {time.time()-t0:.1f} s")
for x in w: print(type(x.message).__name__, str(x.message)[:200])
fm = res.focal_mechanisms
print(fm.columns.tolist())
pf = fm[fm.preferred].copy()
pf["comcat_id"] = pf.event_id.map(comcat_id)
# quality grade from the comment (A-D)
pf["quality"] = pf.comments.astype(str).str.extract(r"quality ([A-F])")[0] if "comments" in pf else np.nan
inputs = ahash.focal_mechanism_inputs(t, inv, model)
arr = ahash.focal_mechanisms_arrays(**inputs, **HASH_KW)
q = pd.DataFrame({k: arr[k] for k in ("event_id", "status", "quality", "n_polarities", "azimuthal_gap", "takeoff_gap", "n_acceptable")})
print(q.status.value_counts().to_dict(), q.quality.value_counts().to_dict())
pf = pf.drop(columns=["quality"]).merge(q, on="event_id", how="left")
scsn = pd.read_csv(OUT / "scsn_mechanisms.csv").query("kind == 'focal-mechanism'")
j = pf.merge(scsn, on="comcat_id", how="inner")
j["kagan"] = [kagan_angle((a, b, c), (d, e, f)) for a, b, c, d, e, f in zip(j.strike_1, j.dip_1, j.rake_1, j.strike, j.dip, j.rake)]
pf.to_pickle(OUT / f"hash_{label}.pkl"); j.to_pickle(OUT / f"hash_{label}_vs_scsn.pkl")
summ = {"n_events_ge8_pol": int((npol >= 8).sum()), "n_mechanisms": int(len(pf)), "quality": pf.quality.value_counts().to_dict(),
        "n_matched_scsn": int(len(j)), "kagan_median": float(j.kagan.median()),
        "kagan_by_quality": j.groupby("quality").kagan.median().round(1).to_dict(),
        "n_by_quality": j.groupby("quality").size().to_dict(),
        "frac_kagan_lt_30": float((j.kagan < 30).mean())}
json.dump(summ, open(OUT / f"hash_{label}.json", "w"), indent=1); print(json.dumps(summ, indent=1))
