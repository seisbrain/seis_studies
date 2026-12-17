# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Waveform cross-correlation differential times (seis.waveform.correlation_differential_times)
for the M >= 1.0 events with waveforms, plus a noise null distribution."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import glob, json, time, warnings
import numpy as np, pandas as pd
import seis
import seis.waveform as wf
from seis import core, locate
from common import *

t0 = time.time()
files = sorted(glob.glob(str(ROOT / "data/waveforms/events/*.mseed")))
st = seis.Stream()
for f in files:
    try:
        st += seis.read(f)
    except Exception as e:  # reported; none in the study's run
        print("skip", f, type(e).__name__)
print(f"read {len(files)} files, {len(st)} traces in {time.time()-t0:.1f} s")
t0 = time.time()
st = st.split()  # gaps -> separate traces (filters refuse masked data)
proc = st.detrend("linear").taper(0.05, max_length=1.0).filter("bandpass", freqmin=1.5, freqmax=15.0, zerophase=True)
print(f"processed in {time.time()-t0:.1f} s")
ev = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id
located = load_tables("tables_hypo")
keep = set(ev)
sub = core.EventTables(**{n: getattr(located, n)[getattr(located, n).event_id.isin(keep)] if "event_id" in getattr(located, n) else getattr(located, n) for n in NAMES})
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    cc = wf.correlation_differential_times(sub, proc, max_separation=5000.0)
print(f"cc: {len(cc)} rows in {time.time()-t0:.1f} s")
for x in w: print(type(x.message).__name__, str(x.message)[:400])
ct = locate.catalog_differential_times(sub, max_separation=5000.0)
print(f"catalog pairs*obs tried: {len(ct)}")
# noise null: every pick moved 3 s before its origin
noise = sub.copy()
otime = noise.origins.query("preferred").set_index("event_id").time
noise.picks["time"] = noise.picks.event_id.map(otime) - pd.Timedelta("3s")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    null = wf.correlation_differential_times(noise, proc, max_separation=5000.0)
res = {"n_events": len(keep), "n_traces": len(st), "n_ct_tried": len(ct), "n_cc": len(cc),
       "cc_quantiles": cc.cc.quantile([0.1, 0.5, 0.9]).round(3).to_dict(),
       "null_q": {p: {str(q): float(null[null.phase == p].cc.quantile(q)) for q in (0.5, 0.95, 0.99)} for p in ("P", "S")},
       "n_by_phase": cc.phase.value_counts().to_dict()}
for p in ("P", "S"):
    thr = res["null_q"][p]["0.99"]; res[f"n_{p}_above_null99"] = int(((cc.phase == p) & (cc.cc >= thr)).sum())
print(json.dumps(res, indent=1))
cc.to_pickle(OUT / "dt_cc.pkl"); null.to_pickle(OUT / "dt_cc_null.pkl")
json.dump(res, open(OUT / "cc_summary.json", "w"), indent=1)
