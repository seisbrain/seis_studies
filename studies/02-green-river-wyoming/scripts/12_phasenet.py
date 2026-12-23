# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""PhaseNet (SeisBench, through seis.pick.seisbench) picks on the event windows since 2018-08: checked
against the UUSS P and S picks, used to add S picks, and to count uncatalogued events in the windows."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import pandas as pd
from seis.pick import seisbench
import seisbench.models as sbm
from common import (
    DETAIL_START,
    OUT,
    load_tables,
    load_wf_inventory,
    one_sensor,
    p_picks_with_phase,
    read_event_stream,
    uuss_model,
)
from seis import core
from seis.core import geo, traveltime

tables, cid = load_tables()
inv = load_wf_inventory()
sta = (
    core.station_table(inv)
    .drop_duplicates(["network", "station"])
    .set_index(["network", "station"])
)
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
H = hyp["results"]["fixed_terms"]
model = uuss_model(datum=1990.0)
terms = hyp["terms"]
uu = p_picks_with_phase(tables)
WEIGHTS = "2"  # the PhaseNet "original" weights version this study ran with
model_pn = sbm.PhaseNet.from_pretrained("original", version_str=WEIGHTS)
rows, extra, caught = [], [], []
for ev in H.index[H.time >= DETAIL_START]:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    st = one_sensor(st).select(channel="[HBE]H?")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pk = seisbench.pick(model_pn, st, P_threshold=0.3, S_threshold=0.3)
    caught += [(x.category.__name__, str(x.message)[:200]) for x in w]
    o = H.loc[ev]
    t0 = pd.Timestamp(o.time)
    pred = []
    for (net, s), g in pk.groupby(["network", "station"]):
        if (net, s) not in sta.index:
            continue
        r = sta.loc[(net, s)]
        d, az, _ = geo.gps2dist_azimuth(
            o.latitude, o.longitude, r.latitude, r.longitude
        )
        for ph in ("P", "S"):
            tt, _ = traveltime.first_arrival(
                model,
                o.depth,
                d,
                ph,
                receiver_depth=min(max(-r.elevation, -1990.0), o.depth),
            )  # the model starts at the datum
            # elevation is in the ray (receiver_depth); add the structural part of the station term
            exp = t0 + pd.Timedelta(
                seconds=tt + terms.get((s, ph), 0.0) - hyp["elev"].get((s, ph), 0.0)
            )
            gp = g[g.phase_hint == ph]
            if len(gp) == 0:
                continue
            dt = (gp.time - exp).dt.total_seconds()
            win = 1.5 if ph == "P" else 3.0
            k = dt.abs().idxmin()
            if abs(dt[k]) <= win:
                rows.append(
                    {
                        "event_id": ev,
                        "network": net,
                        "station": s,
                        "location": gp.loc[k, "location"],
                        "phase": ph,
                        "time": gp.loc[k, "time"],
                        "strength": gp.loc[k, "strength"],
                        "dist": d,
                        "pred_res": dt[k],
                    }
                )
    # picks at the two closest stations not explained by the event: other events in the window
    loc = pk[pk.station.isin(["SVWY", "GAWY"]) & (pk.phase_hint == "P")]
    for r in loc.itertuples():
        if (r.time - t0).total_seconds() > 8.0:
            extra.append(
                {
                    "event_id": ev,
                    "station": r.station,
                    "time": r.time,
                    "after_s": (r.time - t0).total_seconds(),
                    "strength": r.strength,
                }
            )
pn = pd.DataFrame(rows)
pn["comcat_id"] = pn.event_id.map(cid)
ex = pd.DataFrame(extra)
pn.to_pickle(OUT / "phasenet_picks.pkl")
ex.to_pickle(OUT / "phasenet_extra.pkl")
# compare with UUSS picks
u = uu[uu.phase_hint.isin(["P", "S"])][
    ["event_id", "network", "station", "phase_hint", "time"]
].rename(columns={"phase_hint": "phase", "time": "uu_time"})
u = u.drop_duplicates(["event_id", "network", "station", "phase"])
j = pn.merge(u, on=["event_id", "network", "station", "phase"], how="left")
j["diff"] = (j.time - j.uu_time).dt.total_seconds()
summ = {
    "events": int(pn.event_id.nunique()),
    "pn_picks": pn.phase.value_counts().to_dict(),
}
for ph in ("P", "S"):
    jj = j[(j.phase == ph) & j["diff"].notna()]
    summ[f"{ph}_vs_uu"] = {
        "n": int(len(jj)),
        "median_s": round(float(jj["diff"].median()), 3),
        "mad_s": round(float((jj["diff"] - jj["diff"].median()).abs().median()), 3),
        "frac_within_0.1s": round(float((jj["diff"].abs() <= 0.1).mean()), 3),
        "frac_within_0.5s": round(float((jj["diff"].abs() <= 0.5).mean()), 3),
    }
    summ[f"{ph}_new_where_uu_has_none"] = int(
        ((j.phase == ph) & j["diff"].isna()).sum()
    )
# extra events: cluster P picks at SVWY/GAWY within 4 s of each other
if len(ex):
    ex = ex.sort_values(["event_id", "time"])
    n_extra = 0
    for ev, g in ex.groupby("event_id"):
        t = g.time.sort_values().values
        groups = np.split(
            t,
            np.where(np.diff(t).astype("timedelta64[ms]").astype(float) > 4000)[0] + 1,
        )
        n_extra += sum(1 for x in groups if len(x) >= 1)
    summ["windows_with_later_local_p_detections"] = int(ex.event_id.nunique())
    summ["later_local_p_groups"] = int(n_extra)
    summ["later_both_stations"] = int(
        sum(1 for ev, g in ex.groupby("event_id") if set(g.station) == {"SVWY", "GAWY"})
    )
summ["warnings"] = sorted(set(caught))[:5]
summ["weights"] = f"PhaseNet original, version {WEIGHTS}"
(OUT / "phasenet_summary.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))
