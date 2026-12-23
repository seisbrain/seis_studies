# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Waveform cross-correlation differential times (seis.waveform.correlation_differential_times)
for the M >= 1.0 events with waveforms, plus a noise null distribution."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time, warnings
import pandas as pd
import seis
import seis.waveform as wf
from seis import locate
from common import OUT, band_passed, batches, compact_times, load_tables, tapered


# Filter in blocks, retaining only the processed records needed across blocks.
records = []
ev = []
for ids, st in batches():
    records.extend(
        band_passed(tapered(st.detrend("time")), 1.5, 15.0)
    )
    ev.extend(ids)
del st
# `pass_filter`, which pads the ends, would refuse these; `band_passed` keeps them, as the runs before
# did. They are shorter than a window (1.25 s), so no differential time can come from one.
n_short = sum(len(record.get_coord("time")) <= 27 for record in records)
print(f"records of 27 samples or fewer, filtered and kept: {n_short}")
proc = seis.Spool(records)
del records
keep = set(ev)
sub = load_tables("tables_hypo").select(ev)
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    cc = wf.correlation_differential_times(sub, proc, max_separation=5000.0)
elapsed = time.time() - t0
print(f"cc: {len(cc)} rows in {time.time() - t0:.1f} s")
for x in w:
    print(type(x.message).__name__, str(x.message)[:400])
n_ct = len(locate.catalog_differential_times(sub, max_separation=5000.0))
print(f"catalog pairs*obs tried: {n_ct}")
# noise null: every pick moved 3 s before its origin
otime = sub.origins.query("preferred").set_index("event_id").time
noise = sub.picks
noise["time"] = noise.event_id.map(otime) - pd.Timedelta("3s")
noise = sub.replace(picks=noise)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    null = wf.correlation_differential_times(noise, proc, max_separation=5000.0)
res = {
    "seconds": elapsed,
    "n_events": len(keep),
    "n_traces": int(proc.get_channels().n_records.sum()),
    "n_short_records": n_short,
    "n_ct_tried": n_ct,
    "n_cc": len(cc),
    "cc_quantiles": cc.cc.quantile([0.1, 0.5, 0.9]).round(3).to_dict(),
    "null_q": {
        p: {
            str(q): float(null[null.phase == p].cc.quantile(q))
            for q in (0.5, 0.95, 0.99)
        }
        for p in ("P", "S")
    },
    "n_by_phase": cc.phase.value_counts().to_dict(),
}
for p in ("P", "S"):
    thr = res["null_q"][p]["0.99"]
    res[f"n_{p}_above_null99"] = int(((cc.phase == p) & (cc.cc >= thr)).sum())
print(json.dumps(res, indent=1))
compact_times(cc).to_pickle(OUT / "dt_cc.pkl")
compact_times(null).to_pickle(OUT / "dt_cc_null.pkl")
json.dump(res, open(OUT / "cc_summary.json", "w"), indent=1)
