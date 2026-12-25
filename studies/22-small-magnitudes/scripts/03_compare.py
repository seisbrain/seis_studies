# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What was measured against the truth. Stops if the clean records of the larger events do not
give the truth back.

Writes to results/: accuracy.csv (errors by cause, way and magnitude), few_stations.csv (ML of the
small events by how many stations the default averages, with it and without a least ratio),
within_two.csv (stress drops within a factor of 2), usable_fits.csv (how many fits of a station
count), coverage.csv (stated errors), order.csv (which of two stress drops is larger), rules.csv
(what is left when events of few stations or much noise go).
Errors of corner frequency and stress drop are in log10: 0.3 is a factor of 2.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from synthetic import coverage, number  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
SMALL = 2.5  # Mw: "small events" are up to this one
truth = pd.read_csv(RESULTS / "sources.csv").rename(columns={"mw": "size"})
ml = pd.read_parquet(RESULTS / "ml.parquet").merge(truth[["event", "size", "ml"]], on="event", suffixes=("", "_true"))
fits = pd.read_parquet(RESULTS / "fits.parquet").merge(truth.assign(mw_true=truth["size"])[
    ["event", "size", "mw_true", "fc", "stress_drop"]], on="event", suffixes=("", "_true"))

ml["error"] = ml.ml - ml.ml_true
parts = [ml.assign(what="ml", way=ml.min_snr.map({2.0: "default", 0.0: "min_snr=0"}))]
three = parts[0].query("way == 'default'").assign(way="default, 3 stations or more")
three["error"] = three.error.where(three.kept >= 3)
parts.append(three)
for what in ("mw", "fc", "stress_drop"):
    log = (lambda x: x) if what == "mw" else np.log10
    found, low, high = fits[what], fits[f"{what}_lower_uncertainty"], fits[f"{what}_upper_uncertainty"]
    part = fits.assign(what=what, error=log(found) - log(fits[f"{what}_true"]))
    part["stated"] = np.where(part.error > 0, log(found) - log(found - low), log(found + high) - log(found))
    parts.append(part)
table = pd.concat(parts, ignore_index=True)[["cause", "draw", "event", "size", "what", "way", "error", "stated", "uncertainty", "kept", "snr"]]
table["stated"] = table.stated.fillna(table.uncertainty)

accuracy = number(table, ["cause", "what", "way", "size"])
accuracy.round(4).to_csv(RESULTS / "accuracy.csv", index=False)

stress = table[(table.what == "stress_drop") & table.error.notna()].assign(within_two=lambda t: t.error.abs() <= np.log10(2))
stress.groupby(["cause", "way", "size"], sort=False).within_two.agg(found="size", within_two="sum").reset_index().to_csv(
    RESULTS / "within_two.csv", index=False)

base = table[(table.cause == "none") & (table.way == "default") & (table["size"] >= 3)]
for what, allowed in (("mw", 0.1), ("fc", np.log10(1.15))):
    off = base[base.what == what].error.abs().median()
    print(f"baseline, {what}: {off:.3f}, allowed {allowed:.3f}")
    if not off <= allowed:
        raise SystemExit("clean records do not give the truth back")

# ML of the small events by the number of stations in the default's average
pair = ml[ml["size"] <= SMALL].pivot_table(index=["cause", "draw", "event", "size"], columns="min_snr", values=["error", "kept"], dropna=False).reset_index()
pair.columns = [a if b == "" else f"{a}_{b:g}" for a, b in pair.columns]
pair = pair.dropna(subset=["kept_2"])
pair["stations"] = pd.cut(pair.kept_2, [-1, 0, 2, 6, 11, 12], labels=["none", "1 or 2", "3 to 6", "7 to 11", "all 12"])
rows = []
for groups in (["cause", "stations"], ["cause", "near"]):
    p = pair.assign(near=np.where(pair.kept_2 < 12, "fewer than 12", "all 12"))
    for key, g in p.groupby(groups, observed=True, sort=False):
        row = dict(cause=key[0], split=groups[1], stations=key[1], events=len(g), different_events=g.event.nunique())
        for name, column in (("default", "error_2"), ("without", "error_0")):
            e = g[column].dropna()
            row |= {f"{name}_found": len(e), f"{name}_bias": e.mean(), f"{name}_median": e.abs().median(), f"{name}_worst_tenth": e.abs().quantile(0.9)}
        rows.append(row)
few = pd.DataFrame(rows)
few.round(4).to_csv(RESULTS / "few_stations.csv", index=False)

# How many fits of a station are usable, and how many averages have none
each = pd.read_parquet(RESULTS / "stations.parquet").merge(truth[["event", "size"]], on="event")
usable = each.assign(usable=each.status == 0).groupby(["cause", "way", "size"], sort=False).agg(fits=("usable", "size"), usable=("usable", "sum"))
lost = fits[fits.mw.isna()].groupby(["cause", "way", "size"]).event.agg(without_average="size", different_events="nunique")
usable.join(lost).fillna(0).astype(int).reset_index().to_csv(RESULTS / "usable_fits.csv", index=False)

shares = coverage(table.assign(ratio=table.error.abs() / table.stated)[lambda t: t.stated > 0], "ratio", ["cause", "what", "way", "size"])
shares.round(4).to_csv(RESULTS / "coverage.csv", index=False)

# Which of two events of one size has the larger stress drop?
rows = []
for (cause, way, size, draw), g in fits.groupby(["cause", "way", "size", "draw"]):
    for a, b in ((1e6, 10e6), (3e6, 10e6), (1e6, 3e6)):
        low, high = (g.stress_drop[np.isclose(g.stress_drop_true, x)].to_numpy() for x in (a, b))
        both = np.isfinite(low)[:, None] & np.isfinite(high)[None]
        rows.append(dict(cause=cause, way=way, size=size, low=a, high=b, pairs=both.sum(), right=((low[:, None] < high[None]) & both).sum()))
order = pd.DataFrame(rows).groupby(["cause", "way", "size", "low", "high"], sort=False)[["pairs", "right"]].sum().reset_index()
order.assign(share=(order.right / order.pairs).round(4)).to_csv(RESULTS / "order.csv", index=False)

# The rules of seis's guide: ML of 3 stations or more, spectra 5 times over the noise or more. Do they
# leave out the bad ones? Bad: ML or Mw more than 0.3 off, a stress drop by more than a factor of 3.
found = table[table.error.notna() & (table.what != "fc") & (table.way != "default, 3 stations or more")]
bad = found.error.abs() > found.what.map({"ml": 0.3, "mw": 0.3, "stress_drop": np.log10(3)})
out = np.where(found.what == "ml", found.kept < 3, found.snr < 5)
counts = found.assign(bad=bad, bad_left_out=bad & out, good=~bad, good_left_out=~bad & out)
counts.groupby(["cause", "what", "way"], sort=False)[["bad", "bad_left_out", "good", "good_left_out"]].sum().reset_index().to_csv(
    RESULTS / "rules.csv", index=False)
print(accuracy.query("cause == 'both'").round(2).to_string(), few.round(2).to_string(), sep="\n")
