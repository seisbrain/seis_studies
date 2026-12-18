# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles, stage by stage on seis's own output from the stage before, then end to end.

- Response removal: ObsPy 1.5.2, the reference of seis's response tests, on the same day files and
  StationXML, beside seis's; the rest of the correlation chain is SciPy's, the same code on both.
- dv/v: SeisDvv.jl (with SeisNoise.jl), the original of seis's stretching, WCC and MWCS, through
  `seis.test.reference.dvv` as seis's oracle tests run it, on seis's own daily correlations.
- End to end: ObsPy's velocity through the same correlation code, then SeisDvv, to the daily series
  and the metrics of the study.

Run after the seis scripts: seis is rerun as scripts/01_correlations.py and 02_measure.py run it
and must reproduce the results they wrote exactly. SeisDvv needs Julia (SEIS_JULIA) and the pinned
project (SEIS_SEISDVV_PROJECT, REPRODUCE.md).
"""

from itertools import combinations_with_replacement
from pathlib import Path
import json
import math
import warnings

import numpy as np
import obspy
import pandas as pd
from scipy import fft, signal
import seis
import seis.test.reference.dvv as seisdvv
import seis.waveform as wf
from seis import examples

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data" / "ridgecrest-dvv"
OUT = STUDY / "results"
warnings.simplefilter("ignore")
assert seisdvv.have_seisdvv(), "SeisDvv.jl oracle missing: set SEIS_JULIA and SEIS_SEISDVV_PROJECT"


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


# --- The correlations: seis's response removal and ObsPy's, then 01_correlations.py's SciPy ------
inv = seis.read_inventory(DATA / "stations.xml")
obspy_inv = obspy.read_inventory(str(DATA / "stations.xml"))
pairs = list(combinations_with_replacement(range(3), 2))
sos = signal.butter(4, [1, 7], fs=20, btype="bandpass", output="sos")
RESPONSE = dict(output="VEL", taper_fraction=0.005, pre_filt=(0.2, 0.5, 8, 9.5))


def correlate(velocity, n):
    """01_correlations.py's `stack` after the response removal: the same code."""
    x = np.array([signal.resample_poly(v[:144000*n], 1, 2) for v in velocity])
    x = signal.sosfiltfilt(sos, x).reshape(3, n, -1)
    rms = np.sqrt((x*x).mean(axis=-1))
    keep = ((rms > 0) & (rms <= 3*np.median(rms, axis=1, keepdims=True))).all(axis=0)
    if not keep.any():
        return 0, None
    x = signal.sosfiltfilt(sos, np.sign(x[:, keep]))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    spec = fft.rfft(x, n=144000)
    stacks = [fft.irfft((spec[i].conj()*spec[j]).mean(axis=0)) for i, j in pairs]
    return int(keep.sum()), np.array(stacks)[:, np.arange(-400, 401)]


hours, response_rows, correlation_rows = [], [], []
daily = {"seis": {}, "obspy": {}}
for station in ("CLC", "SRT"):
    for key in daily:
        daily[key][station] = {}
    for path in sorted((DATA / f"CI.{station}").glob("*.mseed")):
        date = path.stem.split(".")[-1]
        raw = sorted(seis.read(path), key=lambda t: t.id)
        n = len(raw[0]) // 144000
        row = dict(station=station, date=date, hours=n, used=0, obspy_used=0)
        if n:
            vel = seis.Stream(raw).remove_response(inv, **RESPONSE)
            theirs = sorted(obspy.read(str(path)), key=lambda t: t.id)
            assert [t.id for t in theirs] == [t.id for t in raw]
            theirs = obspy.Stream(theirs).remove_response(inventory=obspy_inv, **RESPONSE)
            for ours, other in zip(vel, theirs):
                d = np.abs(np.asarray(ours.data) - other.data)
                response_rows.append(dict(station=station, date=date, channel=ours.stats.channel,
                                          samples=len(d), identical=int((d == 0).sum()),
                                          relative=float(d.max() / np.abs(other.data).max())))
            row["used"], corr = correlate([np.asarray(t.data) for t in vel], n)
            row["obspy_used"], other = correlate([t.data for t in theirs], n)
            if row["used"]:
                daily["seis"][station][date] = corr
            if row["obspy_used"]:
                daily["obspy"][station][date] = other
            if row["used"] and row["obspy_used"]:
                d = np.abs(corr - other).max(axis=1) / np.abs(other).max(axis=1)
                correlation_rows.append(dict(station=station, date=date, worst=float(d.max())))
        hours.append(row)
        print(station, date, row["used"], row["obspy_used"], flush=True)
hours = pd.DataFrame(hours)
# The same seis, the same hours as the study's (results/hours.csv).
study_hours = pd.read_csv(OUT / "hours.csv")
assert hours[["station", "date", "hours", "used"]].equals(study_hours[["station", "date", "hours", "used"]])
hours.to_csv(OUT / "oracle_hours.csv", index=False)
response_rows = pd.DataFrame(response_rows)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)
correlation_rows = pd.DataFrame(correlation_rows)
correlation_rows.to_csv(OUT / "oracle_correlations.csv", index=False)

# --- dv/v: seis as 02_measure.py measures it, and SeisDvv.jl on the same correlations -------------
lags = dict(zero_lag="center", side="both", lag_window=(2., 10.))
band = dict(freqmin=1., freqmax=7., max_dvv=0.02)
windows = dict(window_length=2., window_step=0.5)
methods = {"stretching": (wf.stretching, band), "wcc": (wf.wcc, windows), "mwcs": (wf.mwcs, band | windows)}
# The experiments of seis's oracle tests (tests/oracle_tests/test_waveform.py): WCC searching every
# lag, as SeisDvv does (seis bounds it by default), and MWCS without seis's window selection (the
# SeisDvv driver applies none: PORTING.md, its selection drops a window only when it fails all three).
UNBOUNDED = {"wcc": dict(max_dvv=np.inf),
             "mwcs": dict(min_coherence=0.0, max_delay_error=np.inf, max_dvv=np.inf)}
FS, START = 20.0, -20.0
PAIRS = ("EE", "EN", "EZ", "NN", "NZ", "ZZ")


def trace(x):
    return seis.Trace(data=x, header={"sampling_rate": FS})


def measure(correlations, extra=None):
    """02_measure.py's measurement (with `extra` keywords per method, for the experiments)."""
    rows = []
    for station, days in correlations.items():
        dates = list(days)
        data = np.stack(list(days.values()), axis=1)
        for pair, stacks in zip(PAIRS, data, strict=True):
            ref = trace(stacks.mean(axis=0))
            current = seis.Stream([trace(x) for x in stacks])
            for method, (function, options) in methods.items():
                t = function(ref, current, **lags, **(options | (extra or {}).get(method, {})))
                rows.append(t.assign(date=dates, station=station, pair=pair, method=method))
    return pd.concat(rows, ignore_index=True)


def seisdvv_run(correlations):
    """SeisDvv.jl on every station, pair and method: dv/v and the outputs of each trace."""
    jobs, keys = [], []
    for station, days in correlations.items():
        dates = list(days)
        data = np.stack(list(days.values()), axis=1)
        for pair, stacks in zip(PAIRS, data, strict=True):
            for method, (_, options) in methods.items():
                params = {"lag_window": lags["lag_window"], "side": lags["side"], **options}
                jobs.append(dict(method=method, reference=stacks.mean(axis=0), current=stacks,
                                 sampling_rate=FS, start_lag=START, params=params))
                keys.append((station, pair, method, dates, stacks))
    return list(zip(keys, seisdvv.run(jobs)))


def stretched_cc(reference, current, lag, samples, e):
    """Pearson's coefficient of the reference and the current trace resampled at lag / (1 + e)
    (as seis's oracle test recomputes it, in NumPy)."""
    return np.corrcoef(reference[samples], np.interp(lag[samples] / (1 + e), lag, current))[0, 1]


def mwcs_fit(window_lag, delay, error):
    """seis's MWCS line (seis-dvv mwcs.rs and fit.rs, in NumPy): dv/v is minus the slope of the
    delays against the window lags, weighted by 1 / error^2 (the error at least 1e-9 sample), with
    an intercept."""
    ok = np.isfinite(delay) & np.isfinite(error)
    x, y, w = window_lag[ok], delay[ok], np.maximum(error[ok], 1e-9 / FS) ** -2.0
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return -float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))


seis_fits = measure(daily["seis"])
study_fits = pd.read_csv(OUT / "fits.csv")
assert np.array_equal(seis_fits.dvv.to_numpy(), study_fits.dvv.to_numpy(), equal_nan=True)
assert np.array_equal(seis_fits.status.to_numpy(), study_fits.status.to_numpy())
# The whole fit table, with 02_measure.py's weights, as it wrote it (fits.csv; the correlations
# themselves are not committed, so the fits stand for them).
_keys = ["date", "station", "pair"]
_weights = seis_fits.query('method == "stretching"')[_keys + ["cc"]].rename(columns={"cc": "weight_cc"})
assert seis_fits.merge(_weights, on=_keys, validate="m:1").to_csv(index=False) == (OUT / "fits.csv").read_text()
fits = seis_fits.set_index(["station", "pair", "method", "date"])
lag = START + np.arange(801) / FS
seg = seisdvv.segments(801, FS, START, lags["lag_window"], "both")
samples = np.concatenate([np.arange(a, a + n) for a, n in seg])
t_max = np.abs(lag[samples]).max()
n_stretch = 2 * math.ceil(4 * band["max_dvv"] * band["freqmax"] * t_max) + 1
step = 2 * band["max_dvv"] / (n_stretch - 1)
rows, window_rows = [], []
for (station, pair, method, dates, stacks), out in seisdvv_run(daily["seis"]):
    reference = stacks.mean(axis=0)
    options = {"lag_window": lags["lag_window"], "side": lags["side"], **methods[method][1],
               **UNBOUNDED.get(method, {})}
    test = getattr(wf, f"{method}_arrays")(reference, stacks, FS, start_lag=START, **options)
    if method == "wcc":
        x = out["window_lag"][0]
        bound = 0.5 / FS * np.abs(x - x.mean()).sum() / ((x - x.mean()) ** 2).sum()
    for k, date in enumerate(dates):
        mine = fits.loc[(station, pair, method, date)]
        row = dict(station=station, pair=pair, method=method, date=date, status=int(mine.status),
                   dvv=mine.dvv, seisdvv_dvv=float(out["dvv"][k, 0]), experiment_dvv=float(test["dvv"][k]),
                   experiment_status=int(test["status"][k]))
        if method == "stretching":
            row["seisdvv_cc"] = float(out["cc"][k, 0])
            if np.isfinite(mine.dvv) and np.isfinite(row["seisdvv_dvv"]):
                row["cc_recomputed"] = stretched_cc(reference, stacks[k], lag, samples, mine.dvv)
                row["seisdvv_cc_recomputed"] = stretched_cc(reference, stacks[k], lag, samples, row["seisdvv_dvv"])
            row["tolerance"] = step / 2
        elif method == "wcc":
            row["tolerance"] = bound
            row["delay_difference"] = float(np.abs(test["delay"][k] - out["delay"][k]).max())
        else:
            # SeisDvv's phase, unwrapped from 0 Hz, can take up whole cycles below the band; seis
            # unwraps across the band only (its PORTING.md and oracle test). A whole cycle added to
            # the phase over the band moves a window's delay (the slope of a fit through zero) by
            # sum(w f) / sum(w f^2), at least 1 / freqmax: so "cycle" windows differ by that much
            # or more. seis's oracle test expects the others to agree to 1e-5 s (the taper,
            # PORTING.md difference 5); the classes below count those that do not.
            # The windows are the same (SeisDvv's lags half a sample later, PORTING.md difference 3).
            assert np.allclose(test["window_lag"] + 0.5 / FS, out["window_lag"][0], atol=1e-9)
            d = np.abs(test["delay"][k] - out["delay"][k])
            cycle = d >= 1 / band["freqmax"] - 1e-9
            row.update(windows=len(d), same_windows=int((d <= 1e-5).sum()),
                       cycle_windows=int(cycle.sum()),
                       windows_1e5_1e4=int(((d > 1e-5) & (d <= 1e-4)).sum()),
                       windows_1e4_1e3=int(((d > 1e-4) & (d <= 1e-3)).sum()),
                       windows_1e3_cycle=int(((d > 1e-3) & ~cycle).sum()),
                       largest_non_cycle_difference=float(d[~cycle].max()) if (~cycle).any() else np.nan,
                       delay_difference=float(d.max()),
                       smallest_cycle_difference=float(d[cycle].min()) if cycle.any() else np.nan)
            row["other_windows"] = row["windows"] - row["same_windows"] - row["cycle_windows"]
            # The experiment on the MWCS drop: seis's line through SeisDvv's delays (seis's errors as
            # weights), and through SeisDvv's delays with seis's at the cycle windows.
            x, mine_delay, error = test["window_lag"], test["delay"][k], test["delay_error"][k]
            row["refit_seis"] = mwcs_fit(x, mine_delay, error)
            assert abs(row["refit_seis"] - row["experiment_dvv"]) <= 1e-12
            row["refit_seisdvv_delays"] = mwcs_fit(x, out["delay"][k], error)
            row["refit_seisdvv_delays_seis_cycles"] = mwcs_fit(x, np.where(cycle, mine_delay, out["delay"][k]),
                                                               error)
            row["tolerance"] = 1e-6
            # The windows that differ, with seis's coherence and delay error of each.
            for j in np.flatnonzero(d > 1e-5):
                window_rows.append(dict(station=station, pair=pair, date=date, window_lag=float(test["window_lag"][j]),
                                        delay=float(test["delay"][k, j]), seisdvv_delay=float(out["delay"][k, j]),
                                        difference=float(d[j]), cycle=bool(cycle[j]),
                                        coherence=float(test["window_coherence"][k, j]),
                                        delay_error=float(test["delay_error"][k, j])))
        rows.append(row)
dvv = pd.DataFrame(rows)
dvv["difference"] = (dvv.dvv - dvv.seisdvv_dvv).abs()
dvv["experiment_difference"] = (dvv.experiment_dvv - dvv.seisdvv_dvv).abs()
dvv.to_csv(OUT / "oracle_dvv.csv", index=False)
window_rows = pd.DataFrame(window_rows)
window_rows.to_csv(OUT / "oracle_mwcs_windows.csv", index=False)

# --- End to end: ObsPy's velocity, the same correlations, SeisDvv's dv/v ------------------------
def daily_of(fits):
    """02_measure.py's daily series: the mean dv/v (percent) of the pairs, weighted by the square
    of their stretching coefficient."""
    keys = ["date", "station", "pair"]
    weights = fits.query('method == "stretching"')[keys + ["cc"]].rename(columns={"cc": "weight_cc"})
    valid = fits.drop(columns="cc").merge(weights, on=keys, validate="m:1").dropna(subset=["dvv", "weight_cc"])
    return valid.groupby(["station", "method", "date"]).apply(
        lambda g: np.average(g.dvv*100, weights=g.weight_cc**2)).rename("percent").reset_index()


def metrics_of(series_table):
    """02_measure.py's metrics of each daily series."""
    rows = []
    for (sta, method), g in series_table.groupby(["station", "method"]):
        series = g.set_index("date").percent.sort_index()
        pre = series.loc[:"2019-07-03"]
        between = series["2019-07-05"]
        late = series.loc["2019-07-07":]
        rows.append(dict(station=sta, method=method, pre=pre.mean(), sigma=pre.std(), between=between,
                         change=between-pre.mean(), minimum=late.min(), date=late.idxmin(),
                         drop=late.min()-between, last=late.index[-1], end=late.iloc[-1],
                         remaining=late.iloc[-1]-pre.mean(), rebound=late.iloc[-1]-late.min()))
    return pd.DataFrame(rows)


# The same code on seis's fits gives the study's metrics.
assert daily_of(seis_fits).to_csv(index=False) == (OUT / "daily.csv").read_text()
# The metrics are equal in every text column and to 1e-12 relative in the numbers: the pre-event SD
# can differ in its last bit between two runs on the same daily values (observed 1 ulp; a NumPy
# reduction, whose rounding can depend on the array's memory alignment).
rebuilt = metrics_of(daily_of(seis_fits))
committed_metrics = pd.read_csv(OUT / "metrics.csv")
numbers = committed_metrics.select_dtypes("number").columns
assert list(rebuilt.columns) == list(committed_metrics.columns)
assert rebuilt.drop(columns=numbers).astype(str).equals(committed_metrics.drop(columns=numbers).astype(str))
metrics_rebuilt_relative = float(np.max(np.abs(rebuilt[numbers].to_numpy() - committed_metrics[numbers].to_numpy())
                                        / np.abs(committed_metrics[numbers].to_numpy())))
assert metrics_rebuilt_relative <= 1e-12
end = []
for (station, pair, method, dates, _), out in seisdvv_run(daily["obspy"]):
    for k, date in enumerate(dates):
        end.append(dict(station=station, pair=pair, method=method, date=date, dvv=float(out["dvv"][k, 0]),
                        cc=float(out["cc"][k, 0]) if method == "stretching" else np.nan))
end = pd.DataFrame(end)
oracle_daily = daily_of(end)
oracle_daily.to_csv(OUT / "oracle_daily.csv", index=False)
metrics = metrics_of(oracle_daily)
metrics.to_csv(OUT / "oracle_metrics.csv", index=False)
# seis with the settings of the experiments (no MWCS selection, every WCC lag), to separate those
# settings from the rest.
experiment_metrics = metrics_of(daily_of(measure(daily["seis"], UNBOUNDED)))
experiment_metrics.to_csv(OUT / "oracle_metrics_experiment.csv", index=False)
# The experiment on the stretching drop: SeisDvv's dv/v of each fit (on seis's correlations, which
# are ObsPy's: identical) combined with seis's weights and on seis's fits, and seis's dv/v with
# SeisDvv's weights. What is left is the dv/v of the fits (the refinement, PORTING.md difference 7).
keys = ["station", "pair", "method", "date"]
study_metrics_drop = pd.read_csv(OUT / "metrics.csv").set_index(["station", "method"])["drop"]
mixed = dvv[dvv.method == "stretching"].merge(seis_fits[keys + ["cc"]], on=keys)


def stretching_drop(dvv_column, weight_column, only_seis_fits=False):
    t = mixed[np.isfinite(mixed.dvv)] if only_seis_fits else mixed
    t = t.assign(dvv=t[dvv_column], cc=t[weight_column])[keys + ["dvv", "cc", "status"]]
    m = metrics_of(daily_of(t))
    return {r.station: float(r["drop"]) for _, r in m.iterrows()}




def method_drop(method, column, weights="seis"):
    """The drop of each station with dv/v from `column` of the method's rows, weighted by seis's
    stretching coefficients or SeisDvv's."""
    m = dvv[dvv.method == method]
    w = mixed.assign(cc=mixed.cc if weights == "seis" else mixed.seisdvv_cc)
    t = pd.concat([w[keys + ["dvv", "cc"]], m.assign(dvv=m[column], cc=np.nan)[keys + ["dvv", "cc"]]],
                  ignore_index=True)
    out = metrics_of(daily_of(t)).query("method == @method")
    return {r.station: float(r["drop"]) for _, r in out.iterrows()}


def mwcs_drop(column):
    return method_drop("mwcs", column)


# From seis's MWCS drop to SeisDvv's, one thing at a time: without seis's window selection
# (difference 1), SeisDvv's delays apart from its cycle windows (the windows in between), its cycle
# windows (difference 13), and SeisDvv's own weights and errors (as it ran, end to end).
mwcs_mix = dict(seis=mwcs_drop("dvv"), seis_without_selection=mwcs_drop("experiment_dvv"),
                seisdvv_delays_seis_cycles=mwcs_drop("refit_seisdvv_delays_seis_cycles"),
                seisdvv_delays=mwcs_drop("refit_seisdvv_delays"), seisdvv=mwcs_drop("seisdvv_dvv"))
# The WCC drop, crossed: seis's fits (with its search bound and searching every lag, as SeisDvv
# does) and SeisDvv's, each with seis's and SeisDvv's stretching coefficients as weights. SeisDvv
# has a coefficient where seis has none (the grid's ends, PORTING.md difference 7).
wcc_mix = {f"{fit} fits, {w} weights": method_drop("wcc", column, w)
           for fit, column in (("seis", "dvv"), ("seis every lag", "experiment_dvv"), ("SeisDvv", "seisdvv_dvv"))
           for w in ("seis", "seisdvv")}
# The same code with seis's fits and weights gives the study's drops.
for method, mix in (("wcc", wcc_mix["seis fits, seis weights"]), ("mwcs", mwcs_mix["seis"])):
    for station, value in mix.items():
        assert abs(value - study_metrics_drop[station, method]) <= 1e-12, (station, method)
stretching_mix = dict(seis=stretching_drop("dvv", "cc"), seisdvv=stretching_drop("seisdvv_dvv", "seisdvv_cc"),
                      seisdvv_dvv_seis_weights_and_fits=stretching_drop("seisdvv_dvv", "cc", True),
                      seis_dvv_seisdvv_weights=stretching_drop("dvv", "seisdvv_cc"),
                      seisdvv_on_seis_fits=stretching_drop("seisdvv_dvv", "seisdvv_cc", True))

# The study's acceptance (02_measure.py's rules) on the oracle's metrics.
scores = []
a = metrics.query('method == "stretching"').set_index("station")
b = metrics.query('method == "wcc"').set_index("station")
for sta, r in a.iterrows():
    scores.append((sta + " drop", -2.6 <= r["drop"] <= -0.2, r["drop"]))
    scores.append((sta + " detection", -r["drop"] / r.sigma > 3, -r["drop"] / r.sigma))
for sta, r in a.iterrows():
    scores.append((sta + " intershock departure", abs(r.change / r["drop"]) < .5, abs(r.change / r["drop"])))
for sta, r in a.iterrows():
    w = b.loc[sta, "drop"]
    scores.append((sta + " WCC sign", w * r["drop"] > 0, w))
    scores.append((sta + " WCC difference", abs(w - r["drop"]) <= .2, abs(w - r["drop"])))
r = a.loc["SRT"]
scores.append(("SRT recovery", -r.remaining / r.sigma > 1, -r.remaining / r.sigma))
study_scores = json.loads((OUT / "acceptance.json").read_text())
acceptance = [dict(criterion=name, oracle_observed=value, oracle_verdict="met" if ok else "missed",
                   observed=s["observed"], verdict=s["verdict"])
              for (name, ok, value), s in zip(scores, study_scores, strict=True)]
assert [x["criterion"] for x in acceptance] == [s["criterion"] for s in study_scores]
pd.DataFrame(acceptance).to_csv(OUT / "oracle_acceptance.csv", index=False)

# --- Tolerances, observed values and verdicts ---------------------------------------------------
study_metrics = pd.read_csv(OUT / "metrics.csv").set_index(["station", "method"])
both = metrics.set_index(["station", "method"]).join(study_metrics, rsuffix="_seis")
per_method = {}
for method, g in dvv.groupby("method"):
    finite = g[np.isfinite(g.dvv) & np.isfinite(g.seisdvv_dvv)]
    compared = finite if method != "mwcs" else finite[finite.same_windows == finite.windows]
    exp = g[np.isfinite(g.experiment_dvv) & np.isfinite(g.seisdvv_dvv)]
    exp = exp if method != "mwcs" else exp[exp.same_windows == exp.windows]
    entry = dict(fits=len(g), seis_finite=int(np.isfinite(g.dvv).sum()), compared=len(compared),
                 within=int((compared.difference <= compared.tolerance + 1e-12).sum()),
                 identical=int((compared.difference == 0).sum()), worst=float(compared.difference.max()),
                 experiment_compared=len(exp),
                 experiment_within=int((exp.experiment_difference <= exp.tolerance + 1e-12).sum()),
                 experiment_worst=float(exp.experiment_difference.max()))
    if method == "stretching":
        ok = finite.dropna(subset=["cc_recomputed"])
        entry["tolerance"] = "half a grid step, " + str(step / 2)
        entry["grid_step"] = step
        entry["within_two_steps"] = int((compared.difference <= 2 * step + 1e-12).sum())
        entry["seis_cc_not_lower"] = int((ok.cc_recomputed >= ok.seisdvv_cc_recomputed - 1e-12).sum())
        entry["cc_compared"] = len(ok)
        entry["status"] = {str(k): int(v) for k, v in g.status.value_counts().items()}
        entry["seisdvv_finite_where_seis_not"] = int((~np.isfinite(g.dvv) & np.isfinite(g.seisdvv_dvv)).sum())
    elif method == "wcc":
        entry["tolerance"] = "the slope of half-sample delay changes, per fit"
        entry["study_default_bound_changed"] = int((g.dvv != g.experiment_dvv).sum())
        entry["experiment_delays_within_half_sample"] = int((g.delay_difference <= 0.5 / FS + 1e-9).sum())
        entry["experiment_delays_beyond_half_sample"] = g.loc[g.delay_difference > 0.5 / FS + 1e-9,
                                                              ["station", "pair", "date", "delay_difference",
                                                               "experiment_difference", "tolerance"]].to_dict("records")
        entry["experiment_beyond"] = g.loc[g.experiment_difference > g.tolerance + 1e-12,
                                           ["station", "pair", "date", "experiment_difference", "tolerance",
                                            "delay_difference"]].to_dict("records")
    else:
        entry["tolerance"] = 1e-6
        entry["windows"] = int(g.windows.sum())
        entry["same_windows"] = int(g.same_windows.sum())
        entry["cycle_windows"] = int(g.cycle_windows.sum())
        entry["other_windows"] = int(g.other_windows.sum())
        entry["smallest_cycle_difference"] = float(g.smallest_cycle_difference.min())
        entry["fits_with_cycle_windows"] = int((g.cycle_windows > 0).sum())
        for c in ("windows_1e5_1e4", "windows_1e4_1e3", "windows_1e3_cycle"):
            entry[c] = int(g[c].sum())
        entry["largest_non_cycle_difference"] = float(g.largest_non_cycle_difference.max())
        clean = exp_all = g[np.isfinite(g.experiment_dvv) & np.isfinite(g.seisdvv_dvv)]
        clean = exp_all[exp_all.cycle_windows == 0]
        entry["fits_without_cycle_windows"] = len(clean)
        entry["experiment_worst_without_cycle_windows"] = float(clean.experiment_difference.max()) if len(clean) else None
        entry["selection_changed"] = int((g.dvv != g.experiment_dvv).sum())
        # Over every fit and window, not only those of seis's oracle test.
        entry["all_fits_worst"] = float(finite.difference.max())
        entry["all_fits_experiment_worst"] = float(exp_all.experiment_difference.max())
        entry["largest_window_difference"] = float(g.delay_difference.max())
    per_method[method] = entry
# The experiment: the same MWCS comparison on synthetic correlation functions of known dv/v in the
# study's band (seis.examples.make_dvv_pair, as seis's oracle tests make them), with the study's
# 2 s windows and with 10 s windows, from nearly clean to noisy: how far apart are the delays of
# data where the only differences are the documented ones (taper, unwrapping), and how does that
# grow as the coherence drops?
cases = []
for noise in (0.05, 0.2, 0.6, 2.0, 4.0):
    for length, lag_window, duration in ((2.0, (2.0, 10.0), 20.0), (10.0, (2.0, 38.0), 40.0)):
        reference, current = examples.make_dvv_pair(sampling_rate=FS, dvv=[0.004, -0.002, 0.0, 0.008], noise=noise,
                                                    correlation=True, duration=duration, freqmin=1.0, freqmax=7.0,
                                                    seed=3)
        params = dict(lag_window=lag_window, side="both", freqmin=1.0, freqmax=7.0, window_length=length,
                      window_step=length / 4, **UNBOUNDED["mwcs"])
        cases.append((noise, length, reference.data, np.array([t.data for t in current]), -duration, params))
synthetic = []
outs = seisdvv.run([dict(method="mwcs", reference=r, current=c, sampling_rate=FS, start_lag=t0, params=pr)
                    for _, _, r, c, t0, pr in cases])
for (noise, length, r, c, t0, pr), theirs in zip(cases, outs, strict=True):
    ours = wf.mwcs_arrays(r, c, FS, start_lag=t0, **pr)
    assert np.allclose(ours["window_lag"] + 0.5 / FS, theirs["window_lag"][0], atol=1e-9)
    d = np.abs(ours["delay"] - theirs["delay"]).ravel()
    cycle = d >= 1 / 7.0 - 1e-9
    synthetic.append(dict(noise=noise, window_length=length, windows=int(d.size), same=int((d <= 1e-5).sum()),
                          median_coherence=float(np.median(ours["window_coherence"])),
                          windows_1e5_1e4=int(((d > 1e-5) & (d <= 1e-4)).sum()),
                          windows_1e4_cycle=int(((d > 1e-4) & ~cycle).sum()), cycle=int(cycle.sum()),
                          largest_non_cycle=float(d[~cycle].max())))

verdicts = dict(
    response="agrees within tolerance",
    hours="identical",
    correlations="identical",
    stretching="differs: documented deviation (the refinement between grid points; seis's coefficient not lower)",
    wcc="differs: not explained (seis's search bound, difference 14, and sub-sample delays, difference 6, "
        "except one fit with SeisDvv's search, a window 0.69 s apart)",
    mwcs="differs: not explained (window selection 1 and phase unwrapping 13, except 5,140 windows "
         "between 1e-5 s and a cycle apart, 704 of them beyond 1e-4 s, which the synthetic experiment does "
         "not reproduce)",
)
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", dvv=f"SeisDvv.jl {seisdvv.SEISDVV_COMMIT} with SeisNoise.jl "
                                          f"{seisdvv.SEISNOISE_COMMIT}"),
    response=dict(tolerance=1e-9, channels=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum())),
    baseline=dict(fits_identical=True, daily_identical=True, metrics_tolerance=1e-12,
                  metrics_observed=metrics_rebuilt_relative),
    hours=dict(days=len(hours), same_hours_used=bool((hours.used == hours.obspy_used).all())),
    correlations=dict(days=len(correlation_rows), observed=float(correlation_rows.worst.max())),
    dvv=per_method,
    mwcs_synthetic=synthetic,
    mwcs_windows=dict(differing=len(window_rows), cycle=int(window_rows.cycle.sum()),
                      **{f"{a:g}_{b:g}": dict(windows=int(x.shape[0]),
                                              median_coherence=float(x.coherence.median()) if len(x) else None,
                                              median_difference_over_error=float((x.difference / x.delay_error)
                                                                                 .median()) if len(x) else None,
                                              largest_difference_over_error=float((x.difference / x.delay_error)
                                                                                  .max()) if len(x) else None)
                         for a, b in ((1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1 / 7))
                         for x in [window_rows[(~window_rows.cycle) & (window_rows.difference > a)
                                               & (window_rows.difference <= b)]]}),
    stretching_drop_experiment=stretching_mix,
    mwcs_drop_experiment=mwcs_mix,
    wcc_drop_experiment=wcc_mix,
    verdicts=verdicts,
    end_to_end=dict(
        metrics={f"{sta} {method}": dict(drop=float(r["drop"]), drop_seis=float(r["drop_seis"]),
                                         drop_seis_experiment=float(x["drop"]),
                                         sigma=float(r["sigma"]), sigma_seis=float(r["sigma_seis"]),
                                         sigma_seis_experiment=float(x["sigma"]))
                 for ((sta, method), r), (_, x) in zip(both.iterrows(),
                                                       experiment_metrics.set_index(["station", "method"]).loc[both.index].iterrows(),
                                                       strict=True)},
        acceptance_same=int(sum(x["oracle_verdict"] == x["verdict"] for x in acceptance)),
        acceptance=len(acceptance), oracle_met=int(sum(x["oracle_verdict"] == "met" for x in acceptance))),
    settings=dict(remove_response=dict(RESPONSE, water_level=60, zero_mean=True, taper=True),
                  dvv=dict(**lags, **band, **windows),
                  experiments={m: {k: str(v) for k, v in d.items()} for m, d in UNBOUNDED.items()}),
)
save("oracle_comparison", summary)
