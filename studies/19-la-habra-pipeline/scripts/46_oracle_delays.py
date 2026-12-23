# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""An independent check of the relocation's correlation delays: ObsPy's template match on the
accepted lags.

seis's wf.correlation_differential_times is not a rewrite of an earlier program, so it has no
oracle. As in studies 12 and 16, each accepted lag (cc >= 0.6, the rows supplied to GrowClust) is
measured again with ObsPy's correlate_template (normalize="full", demeaned) on the same filtered
samples as scripts/02_catalog.py: event 1's window (0.25 s before to 0.75 s after its pick, around
the pick's nearest sample) against event 2's trace within 0.2 s of its pick, the components of an
S pick (N, E) averaged after moving each onto the first's lag grid, and the picks' offsets from
their nearest samples added. Of the overlapping per-event windows of the pick's location code that
hold a pick, it takes the one in which the pick is farthest from the ends, as seis does. Its peak
is a whole-sample peak, so it must lie within half a sample of seis's refined lag.

Writes results/oracle_delays.csv (per accepted row) and oracle_delays.json.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from obspy.signal.cross_correlation import correlate_template
import seis
from seis import core
from seis.core import to_obspy, velocity
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo
import seis.waveform as wf

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
PRE, POST, MAX_LAG, THRESHOLD = 0.25, 0.75, 0.2, 0.6
COMPONENTS = {"P": "Z", "S": "NE12"}
warnings.simplefilter("ignore")

# --- seis, as scripts/02_catalog.py ran it ------------------------------------------------------
inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(z, vp, vp / 1.73)
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str}, parse_dates=["time"],
                    usecols=["resource_id", "network", "station", "location", "channel", "phase_hint", "time"])
events = octo.associate(picks, inv, model, depth_range=(0.0, 25000.0), min_picks=8, min_p_picks=4, min_s_picks=2,
                        min_p_and_s_picks=2)
located = hypo.locate(events, inv, model, trial_depth=6000.0)
st = seis.spool(DATA / "waveforms.mseed")
windows = []
for event in core.to_catalog(located):
    for phase in ("P", "S"):
        windows.extend(wf.trim_to(st, event, phase=phase, pre=2.0, post=3.0))
filtered = seis.Spool(windows).pass_filter(time=(2.0, 12.0)).load()
measured = wf.correlation_differential_times(located, filtered, pre=PRE, post=POST, max_lag=MAX_LAG)
accepted = measured[measured.cc >= THRESHOLD].reset_index(drop=True)
committed = json.loads((OUT / "stages.json").read_text())
assert (len(windows), len(measured), len(accepted)) == (committed["windows"], committed["cc"], committed["strong"])
pick_of = {str(p.resource_id): p for e in to_obspy(located) for p in e.picks}
traces = {}
for tr in filtered.to_obspy():
    traces.setdefault((tr.stats.network, tr.stats.station, tr.stats.channel[-1]), []).append(tr)


def window(pick, component, padding):
    """The samples around ``pick`` on ``component``, its fractional offset, the rate and the
    padding, from the window of the station's channel in which the pick is farthest from the ends
    (the first of equals), of the pick's location code where it has one (PASC's picks are on 00 or
    10; the picks carry no channel code)."""
    wid = pick.waveform_id
    key = (wid.network_code, wid.station_code, component)
    holding = [tr for tr in traces.get(key, []) if tr.stats.starttime <= pick.time <= tr.stats.endtime
               and (not wid.location_code or tr.stats.location == wid.location_code)]
    if not holding:
        return None
    tr = max(holding, key=lambda t: min(pick.time - t.stats.starttime, t.stats.endtime - pick.time))
    rate = tr.stats.sampling_rate
    centre = (pick.time.ns - tr.stats.starttime.ns) * rate / 1e9
    k = int(np.floor(centre + 0.5))
    pad = round(padding * rate)
    lo, hi = k - round(PRE * rate) - pad, k + round(POST * rate) + pad + 1
    if lo < 0 or hi > len(tr):
        return None
    return np.asarray(tr.data[lo:hi], dtype=float), centre - k, rate, pad


def obspy_lag(row):
    """The whole-sample lag (s) of ObsPy's normalised template match, as study 12 measures it."""
    functions, shifts, rates = [], [], set()
    for component in COMPONENTS[row.phase]:
        one = window(pick_of[row.pick_id_1], component, 0)
        two = window(pick_of[row.pick_id_2], component, MAX_LAG)
        if one is None or two is None:
            continue
        rates |= {one[2], two[2]}
        shifts.append(one[1] - two[1])
        f = correlate_template(two[0], one[0], mode="valid", normalize="full", demean=True)
        grid = np.arange(len(f))
        functions.append(np.interp(grid + shifts[0] - shifts[-1], grid, f))
        pad, rate = two[3], two[2]
    if not functions:
        return np.nan, np.nan, "no window", 0
    if len(rates) > 1:
        return np.nan, np.nan, "different sampling rates", len(functions)
    return (np.argmax(np.mean(functions, axis=0)) - pad + shifts[0]) / rate, rate, "checked", len(functions)


out = accepted[["event_id_1", "event_id_2", "network", "station", "phase", "cc", "lag", "n_components"]].copy()
out[["obspy_lag", "rate", "status", "obspy_components"]] = [obspy_lag(r) for r in accepted.itertuples()]
out["sample_error"] = (out.obspy_lag - out.lag).abs() * out.rate
# The table, kept small: the event ids without their common prefix, nine digits, and the sampling
# rate in the summary when it is the same for every row.
PREFIX = "smi:local/seis/octo/event/"
assert out.event_id_1.str.startswith(PREFIX).all() and out.event_id_2.str.startswith(PREFIX).all()
rates = sorted(out.rate.dropna().unique())
table = out.assign(event_id_1=out.event_id_1.str.removeprefix(PREFIX),
                   event_id_2=out.event_id_2.str.removeprefix(PREFIX))
table = table.drop(columns="rate") if len(rates) == 1 and out.rate.notna().all() else table
table.to_csv(OUT / "oracle_delays.csv", index=False, float_format="%.9g")
checked = out[out.status == "checked"]
report = dict(
    table=f"results/oracle_delays.csv: event ids without the prefix {PREFIX}"
          + (f"; every row at {rates[0]:g} Hz" if "rate" not in table else ""),
    accepted=len(out),
    checked=len(checked),
    by_status=out.status.value_counts().to_dict(),
    by_phase=checked.phase.value_counts().to_dict(),
    same_components=int((checked.n_components == checked.obspy_components).sum()),
    largest_sample_error=float(checked.sample_error.max()),
    median_sample_error=float(checked.sample_error.median()),
    within_half_a_sample=int((checked.sample_error <= 0.5).sum()),
    tolerance="the whole-sample peak within 0.5 samples of seis's refined lag, for every accepted lag",
    # the page's verdict is "none: no original program"; this is the independent check's outcome
    check="passed" if len(checked) == len(out) and (checked.sample_error <= 0.5).all()
    and (checked.n_components == checked.obspy_components).all() else "failed")
(OUT / "oracle_delays.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(report, indent=2))
