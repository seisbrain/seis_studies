# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Relative relocation with GrowClust from catalog + cross-correlation times.
cc rows are kept where cc >= the 99th percentile of the noise null distribution (per phase)."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time, warnings
import pandas as pd
import seis.locate.growclust as grow
from common import OUT, growclust_table, hk_model, inventory, load_tables, save_tables

NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 50
located = load_tables("tables_hypo")
inv = inventory()
model = hk_model()
cc = pd.read_pickle(OUT / "dt_cc.pkl")
null = pd.read_pickle(OUT / "dt_cc_null.pkl")
thr = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(thr)].drop(
    columns=["lag", "n_components"], errors="ignore"
)
print("cc thresholds", thr, f"kept {len(good)} of {len(cc)}")
summary = {"cc_threshold": thr, "n_cc_kept": len(good), "n_cc_measured": len(cc)}


def caught(w):
    for x in w:
        print("  ", type(x.message).__name__, str(x.message)[:300])


# Keep the published ranking. Catalog times exactly at min_cc also count toward the pair similarity.
MIN_CC = round(min(thr.values()), 2)
ct = pd.read_pickle(OUT / "dt_ct.pkl")
key = ["event_id_1", "event_id_2", "network", "station", "phase"]
dup = ct.set_index(key).index.isin(good.set_index(key).index)
# Share category dictionaries before concatenation so repeated IDs stay compact.
measured = good[ct.columns].copy()
for col in ct.select_dtypes("category"):
    dtype = pd.CategoricalDtype(ct[col].cat.categories.union(measured[col].unique()))
    ct[col] = ct[col].astype(dtype)
    measured[col] = measured[col].astype(dtype)
dt_g = pd.concat([ct[~dup], measured], ignore_index=True)
print(
    f"GrowClust dt: {len(dt_g)} rows ({(~dup).sum()} ct, {len(good)} cc); min_good_cc {MIN_CC}"
)
kw = dict(differential_times=dt_g, fill_cc=MIN_CC, min_good_cc=MIN_CC, seed=1)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    booted = grow.relocate(located, inv, model, n_bootstrap=NBOOT, **kw).catalog
caught(w)
print(f"GrowClust (n_bootstrap={NBOOT}): {time.time() - t0:.1f} s")
summary["grow_seconds"] = time.time() - t0
gtab = growclust_table(booted)
gtab.to_pickle(OUT / "growclust_table.pkl")
# Without the bootstrap for HASH, which would take its relative depth uncertainties for absolute ones.
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    gcat = grow.relocate(located, inv, model, **kw).catalog
caught(w)
save_tables(gcat, "tables_grow")
r = gtab[gtab.relocated]
summary["growclust"] = {
    "n_events": len(gtab),
    "n_relocated": int(gtab.relocated.sum()),
    "n_clusters_ge2": int(r[r.cluster_size >= 2].cluster.nunique()),
    "largest_cluster": int(gtab.cluster_size.max()),
    "boot_eh_m": r.horizontal_uncertainty.quantile([0.25, 0.5, 0.75, 0.9])
    .round(0)
    .to_dict(),
    "boot_ez_m": r.depth_uncertainty.quantile([0.25, 0.5, 0.75, 0.9])
    .round(0)
    .to_dict(),
    "boot_et_s": r.time_uncertainty.quantile([0.5, 0.9]).round(4).to_dict(),
    "rms_p_median": float(r.rms_p.median()),
    "rms_s_median": float(r.rms_s.median()),
}
json.dump(summary, open(OUT / "relocation_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
