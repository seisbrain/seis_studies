# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Our velocities against the published ones (Ekström 2017), period by period. Only numbers over many
pairs are written: results/{by_period,halves,by_length,cycles}.csv and results/{agreement,population}.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seis
from seis import surface

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from published import against, blank, published, scatter, tidy  # noqa: E402
from utah import DATA, MEASURED, OUT, PERIODS, SONG, STATIONS  # noqa: E402

LIMITS = {  # written down before the first run, for the year, the defaults and periods of 20 pairs or more
    "median_difference": 0.5, "share_within_1": 0.68, "share_within_2": 0.90, "share_a_cycle_off": 0.02,
}
theirs = published()
# How good the model is that the cycles are counted with: that of Song et al. (1996)
model = surface.dispersion(SONG, PERIODS).query("velocity_type == 'phase'").set_index("period").velocity
expected = against(theirs[["pair", "period", "distance"]].assign(velocity=theirs.period.map(model)), theirs)
ours = pd.read_csv(MEASURED / "velocities.csv").query("velocity_type == 'phase'")


def summary(both):
    d = both.difference
    return dict(
        median=d.median(), scatter=scatter(d), within_1=(d.abs() <= 1).mean(), within_2=(d.abs() <= 2).mean(),
        stated=(100 * both.uncertainty / both.velocity).median(),
        within_stated=((both.velocity - both.velocity_published).abs() <= both.uncertainty).mean(),
    )


rows, cycles = [], []
for run, curves in ours.groupby("run", sort=False):
    both = against(curves, theirs)
    for period, their in theirs.groupby("period"):
        here = both[both.period == period]
        settled = here[here.cycles_settled]
        halves = 100 * (their.summer - their.winter) / their.velocity
        rows.append(dict(
            run=run, period=period, n_published=len(their), mean_published=their.velocity.mean(),
            reference_median=expected[expected.period == period].difference.median(),
            n_reference_off=expected[expected.period == period].off.sum(),
            n_measured=len(here), n_settled=len(settled), n_settled_off=settled.off.sum(),
            n_unsettled_off=(here.off & ~here.cycles_settled).sum(), **summary(settled),
            n_halves=halves.notna().sum(), halves_median=halves.median(), halves_scatter=scatter(halves.dropna()),
        ))
    # one number of cycles holds for a whole curve
    pairs = both.groupby("pair").agg(settled=("cycles_settled", "first"), off=("cycles", "median"))
    count = pairs.assign(off=pairs.off.round().astype(int)).groupby(["settled", "off"]).size()
    cycles.append(count.rename("n_pairs").reset_index().assign(run=run))
by_period = blank(pd.DataFrame(rows), "n_settled", ["median", "scatter", "within_1", "within_2", "stated", "within_stated"])
by_period = blank(by_period, "n_halves", ["halves_median", "halves_scatter"])
tidy(by_period).to_csv(OUT / "by_period.csv", index=False)
pd.concat(cycles)[["run", "settled", "off", "n_pairs"]].to_csv(OUT / "cycles.csv", index=False)

# The author's summers and winters differ too. At the pairs that seis is sure of they may differ less than
# at all pairs, so both are told.
theirs["halves"] = 100 * (theirs.summer - theirs.winter) / theirs.velocity
bands = {"5 and 6 s": (5, 6), "8 to 20 s": (8, 20), "25 to 40 s": (25, 40), "all": (5, 40)}
settled = against(ours.query("run == 'defaults' and cycles_settled"), theirs).merge(theirs[["pair", "period", "halves"]])
rows = []
for band, limits in bands.items():
    every = theirs[theirs.period.between(*limits)].halves.dropna()
    same = settled[settled.period.between(*limits)].dropna(subset="halves")
    rows.append(dict(band=band, n_all=len(every), halves_scatter_all=scatter(every), n_same=len(same),
                     halves_scatter_same=scatter(same.halves), seis_scatter_same=scatter(same.difference)))
halves = blank(pd.DataFrame(rows), "n_same", ["halves_scatter_same", "seis_scatter_same"])
tidy(halves).to_csv(OUT / "halves.csv", index=False)

# How the difference shrinks: every stack beside the whole year at the same pairs and periods, as a
# short stack has a velocity only where the noise is good.
shorter = against(pd.read_csv(MEASURED / "shorter.csv"), theirs)
longest = shorter.n_months.max()
keys = ["pair", "period"]
year = shorter[(shorter.n_months == longest) & shorter.cycles_settled].set_index(keys).difference.rename("of_year")
rows = []
for n, part in shorter.groupby("n_months"):
    n_stacks = part.first_month.nunique()
    settled = part[part.cycles_settled].join(year, on=keys)
    for band, limits in bands.items():
        s = settled[settled.period.between(*limits)]
        same = s.dropna(subset="of_year")
        rows.append(dict(
            n_months=n, n_stacks=n_stacks, band=band,
            share_measured=len(s) / n_stacks / theirs.period.between(*limits).sum(),
            median=s.difference.median(), scatter=scatter(s.difference), n_off=s.off.sum(), n=len(s),
            n_same=len(same), scatter_same=scatter(same.difference), scatter_of_year=scatter(same.of_year),
        ))
by_length = blank(pd.DataFrame(rows), "n", ["median", "scatter"])
tidy(blank(by_length, "n_same", ["scatter_same", "scatter_of_year"])).to_csv(OUT / "by_length.csv", index=False)

agreement = {}
for run, table in by_period.groupby("run", sort=False):
    enough = table[table.n_settled >= 20]
    found = dict(
        median_difference=enough["median"].abs().max(), share_within_1=enough.within_1.min(),
        share_within_2=enough.within_2.min(), share_a_cycle_off=(enough.n_settled_off / enough.n_settled).max(),
    )
    better = {k: found[k] >= v if k.startswith("share_within") else found[k] <= v for k, v in LIMITS.items()}
    agreement[run] = dict(
        periods=enough.period.tolist(), worst={k: round(float(v), 4 if k.startswith("share") else 2) for k, v in found.items()},
        met={k: bool(v) for k, v in better.items()},
        n_measured_all_pairs=int((ours.run == run).sum()),
        n_settled_all_pairs=int(((ours.run == run) & ours.cycles_settled).sum()),
        n_published=int(table.n_published.sum()), n_measured=int(table.n_measured.sum()),
        n_settled=int(table.n_settled.sum()), n_settled_off=int(table.n_settled_off.sum()),
        n_unsettled_off=int(table.n_unsettled_off.sum()),
    )
(OUT / "agreement.json").write_text(json.dumps(dict(limits=LIMITS, runs=agreement), indent=1) + "\n")
# How long both stations of a pair ran, as a bound on what the author can have
ran = seis.read_inventory(DATA / "stations.xml").channels.groupby("station").agg(begin=("time_min", "min"), end=("time_max", "max"))
of = theirs.drop_duplicates("pair").pair.str.extract(r"\.(?P<a>\w+)-\w+\.(?P<b>\w+)")
both_ran = np.minimum(ran.end[of.a].to_numpy(), ran.end[of.b].to_numpy()) - np.maximum(ran.begin[of.a].to_numpy(), ran.begin[of.b].to_numpy())
windows = pd.read_csv(OUT / "windows.csv").groupby("station")[["n_possible", "n_recorded", "n_used"]].sum().mean()
population = dict(
    n_pairs=len(STATIONS) * (len(STATIONS) - 1) // 2, n_periods=len(PERIODS), n_pairs_published=theirs.pair.nunique(),
    n_published=len(theirs), n_published_8_to_20_s=int(theirs.period.between(8, 20).sum()),
    n_published_error_1_percent=int((abs(theirs.weight - theirs.velocity / 100) < 0.51).sum()),  # m/s: printed to 1
    author_windows_median_of_pairs=float(theirs.n_windows.median()),
    windows_that_both_stations_ran_median_of_pairs=round(float(np.median(both_ran / np.timedelta64(4, "h")))),
    **{f"{name}_windows_mean_of_stations": round(float(n), 1) for name, n in windows.items()},
)
(OUT / "population.json").write_text(json.dumps(population, indent=1) + "\n")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(by_period[by_period.run == "defaults"].round(2).to_string(index=False))
    print(json.dumps(agreement["defaults"]))
