# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: ObsPy 1.5.2, stage by stage on seis's own output from the stage before.

seis's response removal and STA/LTA trigger are ports of ObsPy's, its filter is SciPy's design, and
seis's tests compare them with ObsPy (`tests/inventory/test_inventory_remove_response.py`,
`tests/patch/test_patch_obspy.py`, `tests/pick/test_pick_reference.py`). Here ObsPy runs each stage
of scripts/01_monitor.py on exactly what seis's stage received: the same counts for the mean removal
and taper, seis's tapered counts for the response removal, seis's velocity for the filter, seis's
filtered VHZ less its median for the recursive STA/LTA (seis takes the median out itself), and seis's
characteristic function for the trigger. The end-to-end ObsPy chain of 01_monitor.py, and the
coincidence count on ObsPy's own onsets, are recomputed too.
"""

from pathlib import Path
import json

import numpy as np
import obsplus
import obspy
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from obspy import UTCDateTime
from obspy.signal.trigger import recursive_sta_lta, trigger_onset
from obspy.signal.util import _npts2nfft
from seis import pick
import seis

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
settings = json.loads((OUT / "settings.json").read_text())
start, end = UTCDateTime(settings["begin"]), UTCDateTime(settings["end_exclusive"])
RESPONSE = dict(output="VEL", zero_mean=False, taper=False, water_level=settings["water_level"],
                pre_filt=tuple(settings["prefilter"]))
FILTER = dict(freqmin=settings["band"][0], freqmax=settings["band"][1], corners=settings["corners"],
              zerophase=settings["zerophase"])


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item()) + "\n")


# --- The counts, as scripts/01_monitor.py reads them -------------------------------------------
ds = obsplus.load_dataset("ta_test")
inv = ds.station_client
counts = ds.waveform_client.get_waveforms(starttime=start, endtime=end).sort()
assert not counts.get_gaps()
for tr in counts:
    t = tr.times() + float(tr.stats.starttime)
    tr.data = tr.data[(t >= float(start)) & (t < float(end))]


def peak_error(ours, theirs):
    """The largest absolute difference relative to the oracle's largest absolute value."""
    ours, theirs = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    assert ours.shape == theirs.shape and np.isfinite(ours).all() and np.isfinite(theirs).all()
    return float(abs(ours - theirs).max() / abs(theirs).max())


def warm(ours, theirs):
    """Both functions where the averages have warmed up: before that seis's is NaN and ObsPy's 0."""
    ours = np.asarray(ours, dtype=float)
    return ours[np.isfinite(ours)], theirs[np.isfinite(ours)]


def edge(diff, theirs):
    """How many samples from an end the difference is beyond the filter's tolerance: `pass_filter` pads
    the ends of a record first, and ObsPy's filter does not."""
    beyond = np.flatnonzero(abs(diff) > tolerance["filter"] * abs(theirs).max())
    return int(np.minimum(beyond, len(diff) - 1 - beyond).max()) + 1 if len(beyond) else 0


def padded(tr):
    """SciPy's zero-phase filter, which pads the ends of a record as seis's does."""
    sos = butter(FILTER["corners"], [FILTER["freqmin"], FILTER["freqmax"]], "band", output="sos",
                 fs=tr.stats.sampling_rate)
    return sosfiltfilt(sos, tr.data)


# --- seis, as 01_monitor.py runs it ------------------------------------------------------------
# ObsPy's "cosine" taper of 1 % of the 86,400 samples: its 864 samples span 862 steps from zero.
tapered = seis.spool(counts).demean("time").taper(time=(8620.0, "s")).load()
velocity = tapered.remove_response(inv, **RESPONSE).load()
band = velocity.pass_filter(time=(FILTER["freqmin"], FILTER["freqmax"]), corners=FILTER["corners"]).load()
z = band.select(channel="*Z")
sta, lta = settings["sta"], settings["lta"]
functions = pick.characteristic(z, method="recursive", sta=sta, lta=lta)
table = pick.trigger(z, method="recursive", sta=sta, lta=lta, trigger_threshold=settings["on"],
                     detrigger_threshold=settings["off"], phases={"Z": None})
# ObsPy's traces of seis's samples, to compare them with ObsPy's
tapered, velocity, band, z, functions = (s.to_obspy() for s in (tapered, velocity, band, z, functions))
seis_pairs = {}
for tr in z:
    times = table[table.station == tr.stats.station][["time", "time_max"]]
    seis_pairs[tr.stats.station] = np.rint(
        (times.to_numpy("datetime64[ns]") - np.datetime64(tr.stats.starttime.datetime, "ns"))
        / np.timedelta64(int(round(1e9 / tr.stats.sampling_rate)), "ns")).astype(int)
# The same seis, the same triggers as the study's (results/M11A.csv, M14A.csv).
for name, u in seis_pairs.items():
    study = pd.read_csv(OUT / f"{name}.csv")
    assert (study[["on", "off"]].to_numpy() == u).all(), name

# --- The oracle, stage by stage ----------------------------------------------------------------
# Tolerances: seis's own differential tests against ObsPy, relative to the oracle's largest absolute
# value (docs/about/waveform.qmd, "Validation", for the taper, the filter and the STA/LTA;
# seis-response PORTING.md); the trigger is exact (integer samples). The taper's limit is stricter
# than those tests' 1e-12: the study's own since its first run.
tolerance = dict(demean_taper=1e-15, response=1e-9, filter=1e-12, characteristic=1e-9, trigger=0)
stages = []
o_tapered = counts.copy().detrend("demean").taper(settings["taper_fraction"], type="cosine")
o_velocity = tapered.copy().remove_response(inv, **RESPONSE)
o_band = velocity.copy().filter("bandpass", **FILTER)
for a, b, c, d, e, f in zip(tapered, o_tapered, velocity, o_velocity, band, o_band):
    assert a.id == b.id == d.id == f.id and len(a) == len(b) == len(d) == len(f)
    for stage, ours, theirs in (("demean_taper", a, b), ("response", c, d), ("filter", e, f)):
        diff = np.asarray(ours.data, float) - theirs.data
        stages.append(dict(stage=stage, id=a.id, samples=len(a), identical=int((diff == 0).sum()),
                           largest_difference=float(abs(diff).max()),
                           oracle_peak=float(abs(theirs.data).max()),
                           relative=peak_error(ours.data, theirs.data),
                           **({"edge": edge(diff, theirs.data), "relative_padded": peak_error(ours.data, padded(c))}
                              if stage == "filter" else {})))
for tr, cf in zip(z, functions):
    # seis takes out the median of a record first (docs/about/pick.qmd), and ObsPy does not.
    theirs = recursive_sta_lta(tr.data - np.median(tr.data), int(sta * tr.stats.sampling_rate),
                               int(lta * tr.stats.sampling_rate))
    ours, theirs = warm(cf.data, theirs)
    diff = ours - theirs
    stages.append(dict(stage="characteristic", id=tr.id, samples=len(ours), identical=int((diff == 0).sum()),
                       largest_difference=float(abs(diff).max()), oracle_peak=float(abs(theirs).max()),
                       relative=peak_error(ours, theirs)))
    onsets = trigger_onset(np.asarray(cf.data, float), settings["on"], settings["off"])
    u = seis_pairs[tr.stats.station]
    # The on/off pairs found by both (with unequal counts, a pairwise difference means nothing).
    common = len(set(map(tuple, np.asarray(u).tolist())) & set(map(tuple, np.asarray(onsets).tolist())))
    stages.append(dict(stage="trigger", id=tr.id, samples=max(len(u), len(onsets)), identical=common,
                       seis_triggers=len(u), oracle_triggers=len(onsets),
                       largest_difference=float(abs(u - onsets).max()) if len(u) == len(onsets) and len(u) else
                       (0.0 if len(u) == len(onsets) else None)))
stages = pd.DataFrame(stages)
# Where the response removal's rounding comes from: the response itself, as evalresp (through
# ObsPy) and seis evaluate it on the frequencies of ObsPy's FFT for these traces.
spectra, seis_inv = [], seis.Inventory.from_obspy(inv)
for tr in counts:
    response = inv.get_response(tr.id, tr.stats.starttime)
    nfft = _npts2nfft(tr.stats.npts)
    theirs, freqs = response.get_evalresp_response(tr.stats.delta, nfft, output="VEL")
    ours = seis_inv.get_response(tr.id, tr.stats.starttime).spectrum(freqs, output="VEL")
    spectra.append(dict(id=tr.id, frequencies=len(freqs), identical=int((ours == theirs).sum()),
                        relative=float(abs(ours - theirs).max() / abs(theirs).max())))
spectra = pd.DataFrame(spectra)
spectra.to_csv(OUT / "oracle_response_spectra.csv", index=False)
stages.to_csv(OUT / "oracle_stages.csv", index=False)

# --- The oracle end to end: ObsPy's own chain, as 01_monitor.py runs it --------------------------
e_velocity = counts.copy().detrend("demean").taper(settings["taper_fraction"], type="cosine").remove_response(inv, **RESPONSE)
e_band = e_velocity.copy().filter("bandpass", **FILTER)
e_onsets = {}
end_to_end = []
for a, b, c, d in zip(velocity, e_velocity, band, e_band):
    end_to_end.append(dict(id=a.id, velocity=peak_error(a.data, b.data), filtered=peak_error(c.data, d.data),
                           filtered_padded=peak_error(c.data, padded(b))))
for tr, before, cf in zip(e_band.select(component="Z"), e_velocity.select(component="Z"), functions):
    windows = int(sta * tr.stats.sampling_rate), int(lta * tr.stats.sampling_rate)
    other = padded(before)
    theirs, theirs_padded = recursive_sta_lta(tr.data, *windows), recursive_sta_lta(other - np.median(other), *windows)
    theirs_median = recursive_sta_lta(tr.data - np.median(tr.data), *windows)  # ObsPy's filter, seis's median
    onsets = trigger_onset(theirs, settings["on"], settings["off"])
    u = seis_pairs[tr.stats.station]
    e_onsets[tr.stats.station] = (tr, onsets)
    end_to_end.append(dict(id=tr.id, characteristic=peak_error(*warm(cf.data, theirs)),
                           characteristic_median=peak_error(*warm(cf.data, theirs_median)),
                           characteristic_padded=peak_error(*warm(cf.data, theirs_padded)), seis_triggers=len(u),
                           oracle_triggers=len(onsets),
                           identical_triggers=len(set(map(tuple, np.asarray(u).tolist()))
                                                  & set(map(tuple, np.asarray(onsets).tolist())))))
end_to_end = pd.DataFrame(end_to_end)
end_to_end.to_csv(OUT / "oracle_end_to_end.csv", index=False)
# ObsPy's chain here is the one 01_monitor.py timed and compared: the same differences as its results.
study = pd.read_csv(OUT / "agreement.csv").merge(end_to_end.dropna(subset="velocity"), on="id")
assert (study.velocity_x == study.velocity_y).all() and (study.filtered_x == study.filtered_y).all()
study = pd.read_csv(OUT / "triggers.csv")
assert (study.cf.to_numpy() == end_to_end.characteristic.dropna().to_numpy()).all()

# --- Coincidence on ObsPy's onsets, by 01_monitor.py's rule --------------------------------------
duration = end - start
edges, onsets = [], []
for name in ("M11A", "M14A"):
    tr, pairs = e_onsets[name]
    offset = (tr.stats.starttime.ns - start.ns) / 1e9
    edges.append((offset + lta, min(offset + len(tr) / tr.stats.sampling_rate - lta, duration - lta)))
    onsets.append(offset + pairs[:, 0] / tr.stats.sampling_rate)


def compare(shift):
    (lo, hi), (a, b) = edges
    windows = [(max(lo, a + s), min(hi, b + s)) for s in (shift, shift - duration)]
    live = sum(max(0, y - x) for x, y in windows)

    def covered(t):
        return t[np.logical_or.reduce([(x <= t) & (t < y) for x, y in windows])]
    one, two = covered(onsets[0]), covered((onsets[1] + shift) % duration)
    candidates = sorted((abs(y - x), x, y) for x in one for y in two if abs(y - x) <= settings["coincidence"])
    pairs = []
    for _, x, y in candidates:
        if all(x != u and y != v for u, v in pairs):
            pairs.append((x, y))
    return dict(shift=shift, live=live, n1=len(one), n2=len(two), pairs=len(pairs),
                rate_per_day=len(pairs) * 86400 / live), pairs


observed, pairs = compare(0)
null = pd.DataFrame([compare(duration * i / (settings["shifts"] + 1))[0] for i in range(1, settings["shifts"] + 1)])
study_pairs = pd.read_csv(OUT / "pairs.csv")
study_null = pd.read_csv(OUT / "shifts.csv")
study_summary = json.loads((OUT / "summary.json").read_text())
mine = pd.DataFrame([(str(start + x), str(start + y), y - x) for x, y in pairs], columns=["M11A", "M14A", "lag"])
coincidence = dict(
    oracle={k: observed[k] for k in ("n1", "n2", "pairs", "rate_per_day")},
    seis={k: study_summary[k] for k in ("n1", "n2", "pairs", "rate_per_day")},
    p95=dict(oracle=null.rate_per_day.quantile(.95), seis=study_summary["p95"]),
    identical_pairs=int(len(mine) == len(study_pairs) and (mine[["M11A", "M14A"]] == study_pairs[["M11A", "M14A"]])
                        .all(axis=1).sum()),
    identical_shift_counts=int((null.pairs.to_numpy() == study_null.pairs.to_numpy()).sum()),
    identical_shift_rates=int((null.rate_per_day.to_numpy() == study_null.rate_per_day.to_numpy()).sum()),
    shifts=len(null))

# --- Tolerances, observed values and verdicts --------------------------------------------------
verdicts = {}
for stage, t in tolerance.items():
    d = stages[stages.stage == stage]
    worst = d.relative.max() if stage != "trigger" else d.largest_difference.max()
    met = bool(worst <= t)
    if stage == "trigger":  # equal counts and every pair identical on every channel
        met = met and bool((d.seis_triggers == d.oracle_triggers).all() and (d.identical == d.samples).all())
    verdicts[stage] = dict(tolerance=t, observed=worst, channels=len(d), identical_channels=int(
        (d.identical == d.samples).sum()), met=met)
verdicts["end_to_end"] = dict(
    tolerance=dict(velocity=1e-9, filtered=1e-9, characteristic=1e-9, triggers="equal"),
    observed=dict(velocity=end_to_end.velocity.max(), filtered=end_to_end.filtered.max(),
                  characteristic=end_to_end.characteristic.max(),
                  triggers_identical=int(end_to_end.identical_triggers.sum()),
                  triggers=int(end_to_end.oracle_triggers.sum())),
    met=bool(end_to_end[["velocity", "filtered", "characteristic"]].max().max() <= 1e-9
             and len(t := end_to_end.dropna(subset=["oracle_triggers"])) == len(functions)
             and (t.identical_triggers == t.oracle_triggers).all() and (t.seis_triggers == t.oracle_triggers).all()))
verdicts["coincidence"] = dict(tolerance="equal", met=coincidence["oracle"] == coincidence["seis"]
                               and coincidence["identical_pairs"] == study_summary["pairs"]
                               and coincidence["identical_shift_counts"] == coincidence["shifts"]
                               and coincidence["identical_shift_rates"] == coincidence["shifts"])
# How close seis's characteristic functions come to a threshold: a smaller difference cannot move a trigger.
verdicts["margin"] = min(float(np.nanmin(abs(np.asarray(cf.data) - x))) for cf in functions for x in (settings["on"], settings["off"]))
# The tolerance of seis's response-spectrum tests against evalresp through ObsPy: 1e-10 of the
# peak (crates/seis-response/PORTING.md, "Tolerances").
verdicts["response_spectra"] = dict(tolerance=1e-10, observed=spectra.relative.max(),
                                    identical_values=int(spectra.identical.sum()),
                                    values=int(spectra.frequencies.sum()), met=bool(spectra.relative.max() <= 1e-10))
# seis's zero-phase filter pads the ends of a record and starts from a steady state, as SciPy's does and
# ObsPy's does not (seis's page "About the waveforms"), and seis's trigger takes the median of a record
# out. With SciPy's filter and the median taken out in ObsPy's chain, the differences are within the
# tolerances, and the triggers are the same with both.
verdicts["filter"]["observed_padded"] = stages.relative_padded.max()
verdicts["filter"]["samples_from_an_end"] = int(stages.edge.max())
verdicts["end_to_end"]["observed_median"] = dict(characteristic=end_to_end.characteristic_median.max())
verdicts["end_to_end"]["observed_padded"] = dict(filtered=end_to_end.filtered_padded.max(),
                                                 characteristic=end_to_end.characteristic_padded.max())
explained = {
    "filter": verdicts["filter"]["observed_padded"] <= tolerance["filter"],
    "end_to_end": end_to_end[["velocity", "filtered_padded", "characteristic_padded"]].max().max() <= 1e-9
    and int(end_to_end.identical_triggers.sum()) == int(end_to_end.oracle_triggers.sum()) == int(end_to_end.seis_triggers.sum())}
for name, v in verdicts.items():
    if isinstance(v, dict) and "met" in v:
        v["verdict"] = (("identical" if v.get("observed") == 0 else "agrees within tolerance") if v["met"]
                        else "differs: documented deviation" if explained.get(name)
                        else "differs: not explained (beyond the tolerance)")
verdicts["coincidence"]["verdict"] = ("identical" if verdicts["coincidence"]["met"]
                                      else "differs: not explained (other coincidence counts)")
save("oracle_comparison", dict(oracle=f"ObsPy {obspy.__version__}", verdicts=verdicts, coincidence=coincidence))
