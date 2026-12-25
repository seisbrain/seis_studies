# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Waveform families of the northern (Slate Range / northern Searles Valley) cluster at CI.SLA:
wf.trim_to at the P picks, wf.cluster, and lined-up windows."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import glob, json, warnings
import numpy as np, pandas as pd
import seis
import seis.waveform as wf
from common import OUT, ROOT, band_passed, load_tables, plot_data, tapered, xy

STA = sys.argv[1] if len(sys.argv) > 1 else "SLA"
t = load_tables("tables_hypo")
o = t.origins.query("preferred")
x, y = xy(o.latitude, o.longitude)
cx, cy = xy(35.957, -117.392)
ids = set(o.event_id[np.hypot(x - cx, y - cy) < 3.0])
ev = pd.read_csv(ROOT / "data/waveform_requests/events.csv")
ev = ev[ev.event_id.isin(ids)]
print(len(ids), "events within 3 km of the cluster centre,", len(ev), "with waveforms")
reqs = {}
for f in sorted(glob.glob(str(ROOT / "data/waveform_requests/events/req_*"))):
    first = open(f).readline().split()
    reqs[first[4]] = (
        f.replace("waveform_requests/events", "waveforms/events") + ".mseed"
    )
records = []
for tt in ev.time:
    key = (pd.Timestamp(tt) - pd.Timedelta("10s")).strftime("%Y-%m-%dT%H:%M:%S.%f")
    f = reqs.get(key)
    if f:
        records.extend(seis.spool(f).select(station=STA, channel="HHZ"))
st = seis.Spool(records)
picks = t.picks[
    t.picks.event_id.isin(ev.event_id)
    & (t.picks.station == STA)
    & (t.picks.phase_hint == "P")
]
print(len(st), "records,", len(picks), "P picks at", STA)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    win = wf.trim_to(st, picks, pre=2.0, post=6.0)
for x_ in w:
    print(type(x_.message).__name__, str(x_.message)[:200])
filt = band_passed(tapered(win.detrend("time"), None), 2.0, 12.0)
cl = wf.cluster(filt, max_lag=0.3, min_cc=0.7, linkage="average")
df = cl.traces[["cluster", "time_shift", "stack_cc"]]
sizes = df.cluster.value_counts()
res = {
    "station": STA,
    "n_traces": len(filt),
    "n_clusters": int(len(sizes)),
    "largest": sizes.head(5).to_dict(),
    "median_abs_shift_s": float(df.time_shift.abs().median()),
    "frac_in_families_ge3": float((df.cluster.map(sizes) >= 3).mean()),
}
print(json.dumps(res, indent=1, default=int))
json.dump(res, open(OUT / f"swarm_cluster_{STA}.json", "w"), indent=1, default=int)
lined = wf.trim_to(filt, cl, pre=0.5, post=3.0)

order = np.argsort(df.cluster.to_numpy(), kind="stable")


def lines(windows):
    rows = []
    for row, k in enumerate(order):
        window = windows[k]
        data = window.data[0]
        tt = (
            window.get_array("time") - window.get_array("reference_time")[0]
        ) / np.timedelta64(1, "s")
        m = (tt >= -0.5) & (tt <= 3.0)
        rows.append(
            [
                tt[m],
                data[m] / (abs(data).max() or 1) * 0.8 - row,
                int(df.cluster.iloc[k]),
            ]
        )
    return rows


plot_data(
    f"swarm_cluster_{STA}",
    before=lines(filt),
    after=lines(lined),
    big=sizes.index[sizes > 1][:6],
)
