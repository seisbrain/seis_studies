# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""SeisDvv.jl, which seis's four methods are compared with, on the same correlations.

The first 4 days of each size, all pairs, with the study's settings (SEIS_JULIA and
SEIS_SEISDVV_PROJECT name it: REPRODUCE.md). SeisDvv can't do two things that seis does: bound the
search of `wcc`, and leave out windows of `mwcs` that fail one test. So these two are compared
without them, as seis's own oracle tests do, and once more with them, as the study ran.
Writes results/oracle.csv, results/oracle_accuracy.csv, results/windows.csv (the delays of the
single windows of `mwcs`) and, for `stretching` in the trap, results/oracle_trap.csv.
"""

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import seis.test.reference.dvv as seisdvv  # noqa: E402
from seis._seis import dvv as binding  # noqa: E402  (private: gives the delay of each window)

ROOT = Path(__file__).resolve().parents[1]
RATE, LAGS = case.WAVES["rate"], measuring.LAGS
BAND = dict(zip(("freqmin", "freqmax"), measuring.BROAD))  # the names of the binding
MOST = 0.1  # `max_dvv`: the default
SETTINGS = dict(
    stretching=dict(BAND, max_dvv=MOST),
    mwcs=dict(BAND, window_length=measuring.WINDOW, min_coherence=0.0, max_delay_error=np.inf, max_dvv=np.inf),
    wcc=dict(window_length=measuring.WINDOW, max_dvv=np.inf),
    dtw=dict(b=10, max_dvv=MOST))  # `b`: the default of seis; that of SeisDvv is 1
#: What a dv/v may differ by: rounding; a window's taper; half a step of the search; for `wcc` the
#: slope that delays of half a sample make, as SeisDvv has whole samples (below).
ALLOWED = dict(stretching=MOST / math.ceil(4 * MOST * BAND["freqmax"] * LAGS[1]) / 2, mwcs=1e-6, dtw=1e-12)


def by_hand(reference, current, lag, between, search):
    """The stretch with the best correlation. `between` gives the waveform between its samples: "lines" (straight
    ones) or "exact" (through the Fourier transform). `search` is "fine", in steps of 0.001 %, or "coarse": steps
    of 0.25 % and a cubic spline through the five around the best."""
    use = (np.abs(lag) >= LAGS[0]) & (np.abs(lag) <= LAGS[1])
    r = reference[use] - reference[use].mean()
    fine, values = lag, current
    if between == "exact":  # 20 times as many samples, and straight lines between those
        fine = lag[0] + np.arange(20 * len(current)) / (20 * RATE)
        values = np.fft.irfft(np.fft.rfft(current), len(fine)) * 20
    tried = np.arange(-200, 201) * 1e-5 if search == "fine" else np.linspace(-MOST, MOST, round(MOST / ALLOWED["stretching"]) + 1)
    x = np.interp((lag[use] / (1 + tried[:, None])).ravel(), fine, values).reshape(len(tried), -1)
    x -= x.mean(axis=1, keepdims=True)
    alike = x @ r / np.sqrt((x**2).sum(axis=1))
    best = int(np.argmax(alike))
    if search == "coarse":
        five = slice(best - 3, best + 2)
        spline = CubicSpline(tried[five], alike[five], bc_type="natural")
        tried = np.linspace(tried[best - 2], tried[best + 1], 500)
        best = int(np.argmax(spline(tried)))
    return 100 * tried[best]


def trap():
    """`stretching` where only the noise changes, on every fourth day: by seis, by SeisDvv and by hand.

    By hand it is done as seis does it, as SeisDvv does it, and as seis did it before its repair (seis #254): `same`
    counts the fits within 0.001 % of the program that a row stands for."""
    days = pickle.loads((ROOT / "data" / "stacks" / "trap_plain.pkl").read_bytes())
    which = np.arange(case.BEFORE, len(days), 4)
    r, *current = [p.pass_filter(lag_time=measuring.BROAD) for p in (measuring.stacked(days[:case.BEFORE]), *(days[i] for i in which))]
    season = np.c_[np.ones(len(which)), np.cos(2 * np.pi * which / 365)]
    ran = pd.read_parquet(ROOT / "data" / "measured.parquet").query("method == 'stretching' and case == 'trap_plain'").set_index(["event", "patch"]).dvv.sort_index()
    lag = r.get_array("lag_time") / np.timedelta64(1, "s")
    jobs = [dict(method="stretching", reference=measuring.one_pair(r, pair).data.ravel().astype(float),
                 current=np.array([measuring.one_pair(p, pair).data.ravel() for p in current], float), sampling_rate=RATE,
                 start_lag=float(lag[0]), params=dict(SETTINGS["stretching"], lag_window=LAGS, side="both")) for pair in measuring.PAIRS]
    ways = {"as seis": ("exact", "fine", "seis"), "as SeisDvv": ("lines", "coarse", "SeisDvv"), "as seis before": ("lines", "fine", "")}
    rows = []
    for pair, job, theirs in zip(measuring.PAIRS, jobs, seisdvv.run(jobs)):
        ours = binding.stretching(job["reference"], job["current"], RATE, job["start_lag"], **job["params"])["dvv"]
        np.testing.assert_allclose(ours, ran[pair[0][3] + pair[1][3]].loc[which], rtol=0, atol=1e-9)  # the study's own result
        found = dict(seis=100 * ours, SeisDvv=100 * theirs["dvv"][:, 0])
        for who, (between, search, _) in ways.items():
            found[who] = np.array([by_hand(job["reference"], c, lag, between, search) for c in job["current"]])
        for who, v in found.items():
            stands_for = ways.get(who, ("", "", ""))[2]
            apart = np.abs(v - found[stands_for or who])
            rows.append(pd.DataFrame(dict(who=who, stands_for=stands_for, off=np.abs(v), swing=abs(np.linalg.lstsq(season, v)[0][1]),
                                          near_zero=np.abs(v) < 0.0025, same=apart <= 0.001, apart=apart)))
    out = pd.concat(rows).groupby(["who", "stands_for"], sort=False).agg(
        fits=("off", "size"), median=("off", "median"), swing=("swing", "median"), near_zero=("near_zero", "sum"),
        same=("same", "sum"), largest_apart=("apart", "max")).reset_index()
    out["same"] = out.same.astype(float)
    out.loc[out.stands_for == "", ["same", "largest_apart"]] = np.nan
    out.round(5).to_csv(ROOT / "results" / "oracle_trap.csv", index=False)
    print(out.round(4).to_string(index=False))


def windows():
    """Which windows of `mwcs` take the wrong cycle? Their delays against the true ones, by size of the change and
    by lag, as the study ran it: `wrong` is the part of the windows in the fit that are more than 0.25 s off."""
    folder = ROOT / "data" / "stacks"
    reference = measuring.stacked(pickle.loads((folder / "before.pkl").read_bytes())).pass_filter(lag_time=measuring.BROAD)
    days = [p.pass_filter(lag_time=measuring.BROAD) for p in pickle.loads((folder / "sizes.pkl").read_bytes())]
    truth = pd.read_csv(ROOT / "results" / "days.csv").query("case == 'sizes'").change.to_numpy()
    rows = []
    for pair in measuring.PAIRS:
        t = binding.mwcs(measuring.one_pair(reference, pair).data.ravel().astype(float),
                         np.array([measuring.one_pair(p, pair).data.ravel() for p in days], float), RATE, -measuring.MAX_LAG,
                         **BAND, window_length=measuring.WINDOW, lag_window=LAGS, side="both")
        rows.append(pd.DataFrame(dict(percent=np.repeat(100 * np.abs(truth), len(t["window_lag"])), lag=np.tile(np.abs(t["window_lag"]).round(), len(truth)),
                                      used=t["used"].astype(bool).ravel(), off=np.abs(t["delay"] + truth[:, None] * t["window_lag"]).ravel())))
    table = pd.concat(rows, ignore_index=True)
    table["wrong"] = table.off > 0.25
    used = table[table.used].groupby(["percent", "lag"])
    out = table.groupby(["percent", "lag"]).agg(windows=("used", "size"), used=("used", "mean")).join(used.agg(wrong=("wrong", "mean"), median_off=("off", "median")))
    out = out.reset_index().round(dict(percent=2))
    out.round(4).to_csv(ROOT / "results" / "windows.csv", index=False)
    print(out[out.percent >= 0.5].pivot(index="lag", columns="percent", values="wrong").round(2))


def main():
    folder = ROOT / "data" / "stacks"
    before = measuring.stacked(pickle.loads((folder / "before.pkl").read_bytes())).pass_filter(lag_time=measuring.BROAD)
    days = pd.read_csv(ROOT / "results" / "days.csv").query("case == 'sizes'").reset_index(drop=True)
    first = days.index[days.day < 4]
    stacks = pickle.loads((folder / "sizes.pkl").read_bytes())
    stacks = [stacks[k].pass_filter(lag_time=measuring.BROAD) for k in first]
    study = pd.read_parquet(ROOT / "data" / "measured.parquet").query("case == 'sizes' and lag_from == @LAGS[0]")
    truth = days.change.to_numpy()[first]

    jobs, keys = [], []
    for pair in measuring.PAIRS:
        reference = measuring.one_pair(before, pair).data.ravel().astype(float)
        current = np.array([measuring.one_pair(p, pair).data.ravel() for p in stacks], float)
        for method in measuring.METHODS:
            jobs.append(dict(method=method, reference=reference, current=current, sampling_rate=RATE,
                             start_lag=-measuring.MAX_LAG, params=dict(SETTINGS[method], lag_window=LAGS, side="both")))
            keys.append((pair[0][3] + pair[1][3], method))
    rows, apart = [], []
    for (event, method), job, theirs in zip(keys, jobs, seisdvv.run(jobs)):
        ours = getattr(binding, method)(job["reference"], job["current"], RATE, job["start_lag"], **job["params"])
        ran = study[(study.event == event) & (study.method == method)].set_index("patch").loc[first]
        allowed = ALLOWED.get(method)
        cycles = np.zeros(len(first), int)
        if method == "wcc":
            x = ours["window_lag"] - ours["window_lag"].mean()
            allowed = 0.5 / RATE * np.abs(x).sum() / (x**2).sum()
        elif method == "mwcs":
            off = np.abs(ours["delay"] - theirs["delay"])
            cycles = (off > 1e-3).sum(1)
            apart.append(off[off > 1e-3])
        else:
            np.testing.assert_allclose(ours["dvv"], ran.dvv, rtol=0, atol=1e-9)  # the study's own result
        rows.append(pd.DataFrame(dict(
            event=event, method=method, day=first, truth=truth, seisdvv=theirs["dvv"][:, 0], seisdvv_error=theirs["dvv_error"][:, 0],
            seis=ours["dvv"], seis_ran=ran.dvv.to_numpy(), seis_ran_error=ran.dvv_uncertainty.to_numpy(), windows_differ=cycles, allowed=allowed)))
    table = pd.concat(rows)
    table["difference"] = (table.seis - table.seisdvv).abs()
    table["within"] = table.difference <= table.allowed

    def summary(g):
        return pd.Series(dict(fits=len(g), within=int(g.within.sum()), allowed=g.allowed.max(), median=g.difference.median(), largest=g.difference.max(),
                              no_window_differs=int((g.windows_differ == 0).sum()), of_these_within=int((g.within & (g.windows_differ == 0)).sum())))
    out = table.groupby("method", sort=False).apply(summary, include_groups=False).reset_index()
    # the delays of the windows of `mwcs` that differ: how far apart, in s
    out.loc[out.method == "mwcs", ["differ_tenth", "differ_median", "differ_nine_tenths"]] = np.quantile(np.concatenate(apart), [0.1, 0.5, 0.9])
    out.to_csv(ROOT / "results" / "oracle.csv", index=False, float_format="%.6g")
    print(out.to_string(index=False))

    small = table[table.truth.abs() <= 0.005]

    def accuracy(g):
        row = {}
        for who, value, error in (("seis", g.seis_ran, g.seis_ran_error), ("seisdvv", g.seisdvv, g.seisdvv_error)):
            off = (value - g.truth).abs()
            row |= {f"{who}_median": 100 * off.median(), f"{who}_worst_tenth": 100 * off.quantile(0.9), f"{who}_inside": (off <= error).mean()}
        return pd.Series(row)
    out = small.groupby("method", sort=False).apply(accuracy, include_groups=False).reset_index()
    out.round(5).to_csv(ROOT / "results" / "oracle_accuracy.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
    windows()
    trap()
