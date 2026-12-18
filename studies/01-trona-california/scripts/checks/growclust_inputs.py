# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""GrowClust alone (no bootstrap), with this seis, on a mix of two pipelines' inputs.

Which input makes this run's largest GrowClust cluster? Each input comes from one of two
results folders: this run's working tables (KEEP_TABLES=1) or those of
scripts/checks/first_seis_rerun.sh. scripts/checks/separate_causes.sh runs every mix.

    python -I scripts/checks/growclust_inputs.py OUT_JSON HYPO_RESULTS CT_RESULTS CC_RESULTS [DROP SEED]

HYPO_RESULTS gives the starting locations (tables_hypo/), CT_RESULTS the catalog times
(dt_ct.pkl), CC_RESULTS the correlations (dt_cc.pkl, dt_cc_null.pkl); each also its
tables_clean/ for the channels of older tables. The correlations are kept and combined
with the catalog times as in 15_relocate.py. DROP random rows (numpy seed SEED) are then
removed from GrowClust's catalog rows."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from common import NAMES, hk_model, inventory
from seis import core, locate
import seis.locate.growclust as grow

KEY = ["event_id_1", "event_id_2", "network", "station", "phase"]
TEXT = ["event_id_1", "event_id_2", "network", "station", "location", "channel", "phase"]


def with_channels(t, results):
    """Older tables lack location and channel: take the picks' where both events agree."""
    if "channel" in t:
        return t
    pk = pd.read_pickle(results / "tables_clean" / "picks.pkl")
    pk = pk.assign(phase=pk.phase_hint.astype(str).str[0].str.upper())
    pk = pk[pk.phase.isin(["P", "S"])].drop_duplicates(["event_id", "network", "station", "phase"])
    look = pk.set_index(["event_id", "network", "station", "phase"])[["location", "channel"]].astype(str)
    sides = []
    for s in ("1", "2"):
        idx = pd.MultiIndex.from_arrays(
            [t["event_id_" + s].astype(str), t.network.astype(str), t.station.astype(str), t.phase.astype(str)]
        )
        sides.append(look.reindex(idx).reset_index(drop=True))
    t = t.copy()
    for c in ("location", "channel"):
        a, b = sides[0][c].fillna(""), sides[1][c].fillna("")
        t[c] = a.where(a == b, "").to_numpy()
    return t


def main(out, hypo, ctd, ccd, drop=0, seed=0):
    located = core.EventTables(**{n: pd.read_pickle(hypo / "tables_hypo" / f"{n}.pkl") for n in NAMES})
    cc = pd.read_pickle(ccd / "dt_cc.pkl")
    null = pd.read_pickle(ccd / "dt_cc_null.pkl")
    thr = {ph: float(null[null.phase.astype(str) == ph].cc.quantile(0.99)) for ph in ("P", "S")}
    good = cc[cc.cc >= cc.phase.astype(str).map(thr)].drop(columns=["lag", "n_components"], errors="ignore")
    min_cc = round(min(thr.values()), 2)
    ct = with_channels(pd.read_pickle(ctd / "dt_ct.pkl").assign(cc=min_cc), ctd)
    good = with_channels(good, ccd)
    for t in (ct, good):
        t[TEXT] = t[TEXT].astype(str)
    ct = ct[~ct.set_index(KEY).index.isin(good.set_index(KEY).index)]
    if drop:
        rng = np.random.default_rng(seed)
        ct = ct.drop(index=rng.choice(ct.index.to_numpy(), drop, replace=False))
    dt = pd.concat([ct, good[ct.columns]], ignore_index=True)
    gtab = grow.relocate_tables(
        locate.events_table(located), inventory(), hk_model(), differential_times=dt, min_cc=min_cc, seed=1, n_bootstrap=0
    )
    r = gtab[gtab.relocated]
    res = dict(
        dropped_catalog_rows=drop,
        seed=seed if drop else None,
        rows=len(dt),
        catalog_rows=len(ct),
        correlation_rows=len(good),
        n_relocated=int(gtab.relocated.sum()),
        n_clusters_ge2=int(r[r.cluster_size >= 2].cluster.nunique()),
        largest_cluster=int(gtab.cluster_size.max()),
        rms_p_median=float(r.rms_p.median()),
        rms_s_median=float(r.rms_s.median()),
    )
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) not in (5, 7):
        raise SystemExit(__doc__)
    main(*(Path(a) for a in sys.argv[1:5]), *(int(a) for a in sys.argv[5:7]))
