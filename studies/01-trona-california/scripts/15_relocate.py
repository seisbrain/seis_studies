# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Relative relocation with GrowClust and HypoDD from catalog + cross-correlation times.
cc rows are kept where cc >= the 99th percentile of the noise null distribution (per phase)."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time, warnings
import pandas as pd
import seis.locate.growclust as grow
from seis import locate
import seis.locate.hypodd as hdd
from common import OUT, hk_model, inventory, load_tables, save_tables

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
ct = pd.read_pickle(OUT / "dt_ct.pkl").assign(cc=MIN_CC)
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
    f"GrowClust dt: {len(dt_g)} rows ({(~dup).sum()} ct, {len(good)} cc); min_cc {MIN_CC}"
)
events = locate.events_table(located)
kw = dict(differential_times=dt_g, min_cc=MIN_CC, seed=1)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    gtab = grow.relocate_tables(events, inv, model, n_bootstrap=NBOOT, **kw)
caught(w)
print(f"GrowClust relocate_tables (n_bootstrap={NBOOT}): {time.time() - t0:.1f} s")
summary["grow_seconds"] = time.time() - t0
gtab.to_pickle(OUT / "growclust_table.pkl")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    gcat = grow.relocate(located, inv, model, **kw)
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

del kw, dt_g, ct, dup, cc, null
# --- HypoDD: ph2dt catalog pairs + the same cc rows, the documented schedule for both kinds
dt_h = pd.concat([pd.read_pickle(OUT / "dt_ph2dt.pkl"), good], ignore_index=True)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    htab = hdd.relocate_tables(
        located,
        inv,
        model,
        differential_times=dt_h,
        iterations=hdd.DEFAULTS["iterations_both"],
    )
caught(w)
print(f"HypoDD relocate_tables: {time.time() - t0:.1f} s")
summary["hypodd_seconds"] = time.time() - t0
htab.to_pickle(OUT / "hypodd_table.pkl")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    hcat = hdd.relocate(
        located,
        inv,
        model,
        differential_times=dt_h,
        iterations=hdd.DEFAULTS["iterations_both"],
    )
caught(w)
save_tables(hcat, "tables_hdd")
summary["hypodd"] = {
    "n_relocated": int(htab.relocated.sum()),
    "status": htab.status.value_counts().to_dict(),
    "n_clusters": int(htab[htab.relocated].cluster.nunique()),
    "rms_ct_median": float(htab.rms_ct.median()),
    "rms_cc_median": float(htab.rms_cc.median()),
    "selection": htab.attrs.get("selection"),
}
json.dump(summary, open(OUT / "relocation_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
