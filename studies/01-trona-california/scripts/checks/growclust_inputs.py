# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""GrowClust alone (no bootstrap), with this seis, on a mix of two pipelines' inputs.

Which input makes this run's largest GrowClust cluster (895 events, against 557 with the
first run's seis on the same download)? Each input comes from one of two results folders:
this run's working tables (KEEP_TABLES=1) or those of scripts/checks/first_seis_rerun.sh.

    python -I scripts/checks/growclust_inputs.py OUT_JSON HYPO_RESULTS CT_RESULTS CC_RESULTS

HYPO_RESULTS gives the starting locations (tables_hypo/), CT_RESULTS the catalog times
(dt_ct.pkl), CC_RESULTS the correlations (dt_cc.pkl, dt_cc_null.pkl); each also its
tables_clean/ for the channels of older tables. DROP=n (and DROP_SEED) drops n random
catalog rows first. The numbers are in results/first_seis_rerun.json."""

import json, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from common import NAMES, hk_model, inventory
from seis import core, locate
import seis.locate.growclust as grow

hypo, ctd, ccd = (Path(a) for a in sys.argv[2:5])
located = core.EventTables(**{n: pd.read_pickle(hypo / "tables_hypo" / f"{n}.pkl") for n in NAMES})
inv = inventory(); model = hk_model()
cc = pd.read_pickle(ccd / "dt_cc.pkl"); null = pd.read_pickle(ccd / "dt_cc_null.pkl")
thr = {ph: float(null[null.phase.astype(str) == ph].cc.quantile(0.99)) for ph in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(thr)].drop(columns=["lag", "n_components"], errors="ignore")
MIN_CC = round(min(thr.values()), 2)
ct = pd.read_pickle(ctd / "dt_ct.pkl").assign(cc=MIN_CC)


def with_channels(t, picks_dir):
    if "channel" in t:
        return t
    pk = pd.read_pickle(picks_dir / "tables_clean/picks.pkl")
    pk = pk.assign(phase=pk.phase_hint.astype(str).str[0].str.upper())
    pk = pk[pk.phase.isin(["P", "S"])].drop_duplicates(["event_id", "network", "station", "phase"])
    look = pk.set_index(["event_id", "network", "station", "phase"])[["location", "channel"]].astype(str)
    sides = []
    for s in ("1", "2"):
        idx = pd.MultiIndex.from_arrays([t["event_id_" + s].astype(str), t.network.astype(str),
                                         t.station.astype(str), t.phase.astype(str)])
        sides.append(look.reindex(idx).reset_index(drop=True))
    t = t.copy()
    for c in ("location", "channel"):
        a, b = sides[0][c].fillna(""), sides[1][c].fillna("")
        t[c] = a.where(a == b, "").to_numpy()
    return t


ct = with_channels(ct, ctd)
import os
if os.environ.get("DROP"):  # sensitivity: drop DROP random catalog rows (seed DROP_SEED)
    import numpy as np
    rng = np.random.default_rng(int(os.environ.get("DROP_SEED", "0")))
    ct = ct.drop(index=rng.choice(ct.index.to_numpy(), int(os.environ["DROP"]), replace=False))
good = with_channels(good, ccd)
for t in (ct, good):
    for c in ("event_id_1", "event_id_2", "network", "station", "location", "channel", "phase"):
        t[c] = t[c].astype(str)
key = ["event_id_1", "event_id_2", "network", "station", "phase"]
dup = ct.set_index(key).index.isin(good.set_index(key).index)
dt_g = pd.concat([ct[~dup], good[ct.columns]], ignore_index=True)
events = locate.events_table(located)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    gtab = grow.relocate_tables(events, inv, model, differential_times=dt_g, min_cc=MIN_CC, seed=1, n_bootstrap=0)
r = gtab[gtab.relocated]
res = dict(inputs=dict(hypo=str(hypo), ct=str(ctd), cc=str(ccd)), seconds=time.time() - t0, thresholds=thr,
           rows=len(dt_g), ct_rows=int((~dup).sum()), cc_rows=len(good), n_relocated=int(gtab.relocated.sum()),
           n_clusters_ge2=int(r[r.cluster_size >= 2].cluster.nunique()), largest_cluster=int(gtab.cluster_size.max()),
           rms_p_median=float(r.rms_p.median()), rms_s_median=float(r.rms_s.median()))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
