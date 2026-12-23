# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Waveform cross-correlation differential times and relative relocation (GrowClust, HypoDD) of the events since
2018-08, located by seis Hypoinverse with station terms; waveform families at SVWY (wf.cluster)."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import pandas as pd
import obspy
import seis
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.waveform as wf
from common import (
    DETAIL_START,
    OUT,
    km_xy,
    load_inventory,
    load_tables,
    p_picks_with_phase,
    read_event_stream,
    tapered,
    uuss_model,
)
from seis import core, locate

tables, cid = load_tables()
inv = (
    load_inventory()
)  # every picked station (the waveform inventory holds only those within 1.65 deg)
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
o = cat.origins[cat.origins.preferred].set_index("event_id")
ids = [
    e for e in o.index if o.loc[e, "time"] >= DETAIL_START and o.loc[e, "depth"] < 5000
]
picks = p_picks_with_phase(cat)
picks = picks[picks.event_id.isin(ids) & picks.phase_hint.isin(["P", "S"])]
d = cat.as_dict()
d["picks"] = picks
for k in (
    "events",
    "origins",
    "arrivals",
    "magnitudes",
    "amplitudes",
    "focal_mechanisms",
):
    if k in d and d[k] is not None and "event_id" in d[k]:
        d[k] = d[k][d[k].event_id.isin(ids)]
sub = core.EventTables(**d)
caught = []

# one stream of all events, filtered 2-15 Hz (zero phase); P on Z, S on the horizontals
traces = []
for ev in ids:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    st = (
        st.select(channel="[HBE]H?")
        .merge(fill_value=0)
    )
    traces += list(st)
stream = (
    tapered(seis.spool(obspy.Stream(traces)).demean("time"), None)
    .pass_filter(time=(2.0, 15.0))
    .load()
)
model = uuss_model(datum=1990.0)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ct = locate.catalog_differential_times(sub, max_separation=10000.0)
    cc = wf.correlation_differential_times(
        sub, stream, max_separation=10000.0, pre=0.2, post=1.0, max_lag=0.3
    )
caught += [(x.category.__name__, str(x.message)[:240]) for x in w]
cc_good = cc[cc.cc >= 0.7]
summ = {
    "events": len(ids),
    "ct_rows": int(len(ct)),
    "cc_rows": int(len(cc)),
    "cc_median": round(float(cc.cc.median()), 3),
    "cc_ge_0.7": int(len(cc_good)),
    "cc_ge_0.7_pairs": int(
        cc_good[["event_id_1", "event_id_2"]].drop_duplicates().shape[0]
    ),
    "cc_ge_0.7_by_phase": cc_good.phase.value_counts().to_dict(),
    "cc_ge_0.7_stations": cc_good.station.value_counts().head(10).to_dict(),
}
# GrowClust: rank pairs by the measured correlations; catalog times move events but do not merge clusters
dt_all = pd.concat([ct, cc], ignore_index=True)
res = {}
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        res["growclust"] = grow.relocate(
            sub,
            inv,
            model,
            differential_times=dt_all,
            fill_cc=0.0,
            min_cc=0.7,
            max_pair_station_distance=200000.0,
        )
    except Exception as e:  # report and go on
        summ["growclust_error"] = f"{type(e).__name__}: {e}"[:400]
    try:
        res["hypodd"] = hdd.relocate(
            sub,
            inv,
            model,
            differential_times=dt_all,
            max_centroid_distance=200000.0,
            solver="lsqr",  # SVD, the default, relocates 4 of the 81 (hypodd_svd below)
        )
    except Exception as e:
        summ["hypodd_error"] = f"{type(e).__name__}: {e}"[:400]
caught += [(x.category.__name__, str(x.message)[:240]) for x in w]
for k, r in res.items():
    t = core.to_tables(r)
    oo = t.origins[t.origins.preferred].set_index("event_id")
    moved = oo.method_id.astype(str).str.contains("growclust|hypodd", case=False)
    oo = oo[moved]
    j = oo[["latitude", "longitude", "depth"]].join(
        o[["latitude", "longitude", "depth"]], rsuffix="_0", how="inner"
    )
    x, y = km_xy(j.latitude, j.longitude)
    x0, y0 = km_xy(j.latitude_0, j.longitude_0)
    la = j[j.latitude_0.between(41.53, 41.60) & j.longitude_0.between(-109.93, -109.83)]
    xl, yl = km_xy(la.latitude, la.longitude)
    xl0, yl0 = km_xy(la.latitude_0, la.longitude_0)
    summ[k] = {
        "above_input_top": int((oo.depth < -1990).sum()),
        "relocated": int(len(oo)),
        "shift_km_median": round(float(np.median(np.hypot(x - x0, y - y0))), 3),
        "depth_change_m_median": round(float((j.depth - j.depth_0).median()), 0),
        "depth_bsl_p5_50_95": np.percentile(j.depth, [5, 50, 95]).round(0).tolist()
        if len(j)
        else None,
        "little_america_n": int(len(la)),
        "little_america_iqr_km_before": [
            round(float(np.subtract(*np.percentile(xl0, [75, 25]))), 2),
            round(float(np.subtract(*np.percentile(yl0, [75, 25]))), 2),
        ]
        if len(la) > 3
        else None,
        "little_america_iqr_km_after": [
            round(float(np.subtract(*np.percentile(xl, [75, 25]))), 2),
            round(float(np.subtract(*np.percentile(yl, [75, 25]))), 2),
        ]
        if len(la) > 3
        else None,
    }
    res[k] = oo

# families at SVWY: P windows of the vertical
p_sv = picks[(picks.station == "SVWY") & (picks.phase_hint == "P")]
z = stream.select(station="SVWY", channel="HHZ")
fam = None
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    win = wf.trim_to(z, p_sv, pre=0.5, post=3.0)
    if len(win) > 2:
        fam = wf.cluster(win, max_lag=0.3, linkage="average", min_cc=0.7)
caught += [(x.category.__name__, str(x.message)[:240]) for x in w]
if fam is not None:
    ccm = fam.pairs.data
    off = ccm[~np.eye(len(ccm), dtype=bool)]
    summ["svwy_family"] = {
        "traces": int(len(ccm)),
        "pair_cc_median": round(float(np.nanmedian(off)), 3),
        "pairs_cc_ge_0.7": float(np.mean(off >= 0.7)),
    }
    summ["svwy_family"]["clusters"] = (
        fam.traces.cluster.value_counts().head(8).to_dict()
    )
summ["warnings"] = sorted(set(caught))[:15]
# HypoDD with its default solver, SVD, which takes no damping: why the study uses LSQR
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    svd = hdd.relocate_tables(
        sub, inv, model, differential_times=dt_all, max_centroid_distance=200000.0
    )
summ["hypodd_svd"] = {
    "relocated": int(svd.relocated.sum()),
    "left_out": svd[~svd.relocated].reason.value_counts().to_dict(),
}
pickle.dump(
    {"ct": ct, "cc": cc, "results": res, "family": fam, "ids": ids, "windows": win},
    open(OUT / "relocation.pkl", "wb"),
)
(OUT / "relocation_summary.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))
