# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""P first-motion polarities from waveforms (seis.pick.polarity, Pugh et al. 2016) at the UUSS P picks,
compared with the UUSS analyst polarities."""

import json
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import pandas as pd
from seis import pick
from common import (
    DETAIL_START,
    OUT,
    load_tables,
    load_wf_inventory,
    p_picks_with_phase,
    read_event_stream,
)
from seis import core

tables, cid = load_tables()
inv = load_wf_inventory()
ch = core.channel_table(inv)
# channels whose vertical points down (dip +90) would flip the first motion
flipped = (
    set(
        ch[
            (ch.channel.str[-1] == "Z")
            & (ch.get("dip", pd.Series(-90, index=ch.index)) > 0)
        ].apply(lambda r: f"{r.network}.{r.station}.{r.location}.{r.channel}", axis=1)
    )
    if "dip" in ch
    else set()
)
picks = p_picks_with_phase(tables)
o = tables.origins[tables.origins.preferred].set_index("event_id")
keep_ev = set(o.index[(o.time >= DETAIL_START)]) | {
    e for e, c in cid.items() if c in ("uu50109970", "uu50194715")
}
rows = []
caught = []
for ev, g in picks[picks.event_id.isin(keep_ev) & (picks.phase_hint == "P")].groupby(
    "event_id"
):
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    st = st.select(channel="??Z")
    st = (
        st.split()
        .detrend("linear")
        .taper(0.05, max_length=1.0)
        .filter("highpass", freq=1.0)
    )
    # the pick's own channel may be absent (EH picked, HH archived): use the station's vertical
    g = g.assign(uu_polarity=g.polarity, polarity=None, channel="", location="")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pick.polarity(
            st, g, pick_uncertainty=0.02, pick_offset=0.0, overwrite=True
        )
    caught += [(x.category.__name__, str(x.message)[:200]) for x in w]
    rows.append(res)
pol = pd.concat(rows, ignore_index=True)
pol["comcat_id"] = pol.event_id.map(cid)
pol.to_pickle(OUT / "polarity_wf.pkl")
both = pol[
    pol.uu_polarity.isin(["positive", "negative"])
    & pol.polarity.isin(["positive", "negative"])
]
summ = {
    "events": int(pol.event_id.nunique()),
    "p_picks": int(len(pol)),
    "seis_decided": int(pol.polarity.isin(["positive", "negative"]).sum()),
    "seis_counts": pol.polarity.value_counts(dropna=False).to_dict(),
    "uu_decided": int(pol.uu_polarity.isin(["positive", "negative"]).sum()),
    "both_decided": int(len(both)),
    "agreement": float((both.polarity == both.uu_polarity).mean())
    if len(both)
    else None,
    "seis_decided_where_uu_undecidable": int(
        (
            pol.uu_polarity.eq("undecidable")
            & pol.polarity.isin(["positive", "negative"])
        ).sum()
    ),
    "flipped_channels": sorted(flipped),
    "warnings": sorted(set(caught))[:10],
}
dis = both[both.polarity != both.uu_polarity]
summ["disagreements_by_station"] = dis.station.value_counts().to_dict()
(OUT / "polarity_summary.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))
