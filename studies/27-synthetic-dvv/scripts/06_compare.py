# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What was found, beside the truth. All changes in % from here on.

Writes results/{sizes,smallest,direct_wave,shapes,year,layer}.csv and data/year.parquet for the figure.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import synthetic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOLD = 0.9  # so many of the days have to stand out for a change to count as seen
NEAR = 0.0025  # %, of the truth
JUMP = 1.0  # %: no day of noise is so far off
SLIPPED = 0.25  # an error of more than this part of the change is a slip, not noise


def judged(table, by):
    """The errors and the share inside the stated ones, for each group of `by`."""
    table = table.assign(ratio=table.error.abs() / table.stated)
    out = synthetic.number(table, by).merge(synthetic.coverage(table, "ratio", by), on=by)
    stated = table.groupby(by, sort=False).stated.median().rename("stated_error").reset_index()
    return out.drop(columns="stated").merge(stated, on=by).rename(columns={"events": "values", "share": "inside"})


def fading(year):
    """Why the stated error of `stretching` is too small: its formula (Weaver et al. 2011) takes the
    coda to be as strong at all lags. With noise that is as strong at all lags and a coda r(t) that
    fades, least squares give an error larger by the root of mean(t^2) mean(r^2) / mean(t^2 r^2)."""
    before = pickle.loads((ROOT / "data" / "stacks" / "before.pkl").read_bytes())
    reference = measuring.stacked(before).pass_filter(lag_time=measuring.BROAD)
    rows = []
    for pair in measuring.PAIRS:
        event = pair[0][3] + pair[1][3]
        r = measuring.one_pair(reference, pair).data.ravel().astype(float)
        t = (np.arange(len(r)) - len(r) // 2) / case.WAVES["rate"]
        use = (np.abs(t) >= measuring.LAGS[0]) & (np.abs(t) <= measuring.LAGS[1])
        t2, r2 = t[use] ** 2, r[use] ** 2
        mine = year[(year.case == "year") & (year.method == "stretching") & (year.event == event)]
        rows.append(dict(event=event, scatter=mine.error.std(), stated=mine.stated.median(),
                         expected=np.sqrt(t2.mean() * r2.mean() / (t2 * r2).mean())))
    table = pd.DataFrame(rows).assign(ratio=lambda t: t.scatter / t.stated)
    table.round(5).to_csv(RESULTS / "stretching_error.csv", index=False)
    print(table.round(4).to_string(index=False))


def main():
    days = pd.read_csv(RESULTS / "days.csv")
    days["patch"] = days.groupby("case").cumcount()
    found = pd.read_parquet(ROOT / "data" / "measured.parquet")
    found["records"] = found.case.str.removesuffix("_100").str.removesuffix("_plain")
    found = found.merge(days.rename(columns={"case": "records", "day": "draw"}), on=["records", "patch"])
    found["found"], found["stated"] = 100 * found.dvv, 100 * found.dvv_error

    # how alike a day and the reference are where they are compared
    found["alike"] = found.cc.fillna(found.coherence)

    # sizes: an error is counted along the change, so a bias below 0 is a change that comes out too small
    s = found[(found.case == "sizes") & (found.lag_from == measuring.LAGS[0])].copy()
    s["percent"] = 100 * s["size"]
    way = np.where(s.change < 0, -1.0, 1.0)
    s["along"] = s.found * way
    s["error"] = s.along - s.percent
    sizes = judged(s, ["method", "percent"])
    none = s[s.percent == 0].groupby("method", sort=False).found.apply(lambda v: v.abs().quantile(0.95))
    s["told"] = s.along > s.method.map(none).astype(float)
    s["slipped"] = ~(s.error.abs() <= SLIPPED * s.percent)  # no value counts too
    more = s.groupby(["method", "percent"], sort=False).agg(told=("told", "mean"), slipped=("slipped", "mean"), alike=("alike", "median")).reset_index()
    sizes = sizes.merge(more, on=["method", "percent"])
    sizes.round(5).to_csv(RESULTS / "sizes.csv", index=False)
    print(sizes.round(4).to_string(index=False))
    changed = sizes[sizes.percent > 0]
    smallest = pd.DataFrame(dict(
        outside_95=none,
        smallest_told=changed[changed.told >= TOLD].groupby("method", sort=False).percent.min(),
        largest_right=changed[(changed.percent >= 0.1) & (changed.slipped <= 1 - TOLD)].groupby("method", sort=False).percent.max(),
    )).reset_index()
    smallest.round(5).to_csv(RESULTS / "smallest.csv", index=False)
    print(smallest.to_string(index=False))

    # the direct wave of the farthest pair in the lags: the mean of what is found, as a part of the change
    e = found[(found.case == "sizes") & found["size"].between(0.002, 0.01)].copy()
    e["farthest"] = e.event == "AD"
    e["part"] = e.dvv / e.change
    early = e.groupby(["method", "lag_from", "farthest"], sort=False).part.agg(["count", "median"]).reset_index()
    early.round(4).to_csv(RESULTS / "direct_wave.csv", index=False)
    print(early.round(3).to_string(index=False))

    # the year and the trap: the truth is relative to the mean of the reference's days
    y = found[found.records.isin(["year", "trap"])].copy()
    truth = days[days.case.isin(["year", "trap"])].copy()
    base = truth[truth.patch < case.BEFORE].groupby("case").change.mean()
    y["truth"] = 100 * (y.change - y.records.map(base))
    y["error"] = y.found - y.truth
    y["part"] = np.select([y.draw < case.BEFORE, y.draw < case.QUAKE], ["reference", "before"], "after")
    y = y[y.part != "reference"]
    year = judged(y, ["case", "method"])

    def shape(g):
        day = g.draw.to_numpy()
        ok = g.found.notna().to_numpy()
        design = np.c_[np.ones(len(g)), np.cos(2 * np.pi * day / 365)]
        around = [(day >= case.QUAKE - 10) & (day < case.QUAKE), (day >= case.QUAKE) & (day < case.QUAKE + 10)]
        return pd.Series(dict(jumps=np.mean(np.abs(g.found - g.truth) > JUMP)) | {f"{k}_{name}": v for k, x in (("found", g.found.to_numpy()), ("true", g.truth.to_numpy())) for name, v in (
            ("swing", np.linalg.lstsq(design[ok], x[ok])[0][1]), ("drop", np.nanmean(x[around[1]]) - np.nanmean(x[around[0]])))})
    shapes = y.groupby(["case", "method", "event"], sort=False)[["draw", "found", "truth"]].apply(shape).reset_index()
    shapes.round(5).to_csv(RESULTS / "shapes.csv", index=False)
    year = year.merge(shapes.groupby(["case", "method"], sort=False).agg(
        drop=("found_drop", "mean"), true_drop=("true_drop", "mean"),
        false_swing=("found_swing", lambda v: v.abs().median()), false_swing_most=("found_swing", lambda v: v.abs().max()),
        swing_of_mean=("found_swing", "mean")).reset_index(), on=["case", "method"])
    y["off"], y["near_zero"] = y.error.abs(), y.error.abs() < NEAR
    year = year.merge(y.groupby(["case", "method"], sort=False).agg(largest=("off", "max"), near_zero=("near_zero", "mean")).reset_index(), on=["case", "method"])
    year.round(5).to_csv(RESULTS / "year.csv", index=False)
    print(year.round(4).to_string(index=False))
    fading(y)
    y[["case", "event", "method", "draw", "found", "stated", "truth"]].to_parquet(ROOT / "data" / "year.parquet")

    # the layer: which part of its change comes out
    true = pd.read_csv(RESULTS / "layer_truth.csv")
    keys = ["freqmin", "freqmax", "lag_from", "lag_to"]
    a = found[found.case == "layer"].merge(true, on=["event", *keys])
    a["truth"] = a.part * 100 * case.LAYER
    a["error"] = a.found - a.truth
    layer = judged(a, ["method", *keys]).merge(
        a.groupby(["method", *keys], sort=False).agg(found_percent=("found", "median"), true_percent=("truth", "median"),
                                                       surface_waves=("surface_waves", lambda v: 100 * case.LAYER * v.iloc[0]), cc=("cc", "median")).reset_index(), on=["method", *keys])
    layer.round(5).to_csv(RESULTS / "layer.csv", index=False)
    print(layer.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
