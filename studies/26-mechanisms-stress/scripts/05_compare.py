# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What was found against the truth.

results/mechanisms.csv        how many are found and how far they are from the truth, by network,
                              way and grade; `events` says which: all, or the 20 largest
results/paired.csv            the same events with S/P ratios and without, and with 12 and 30 stations
results/mechanism_errors.csv  the stated errors of single mechanisms, HASH's and ISOLA's
results/stress_accuracy.csv   how far the stress is off: S1, SHmax and phi
results/stress_errors.csv     how often the truth is inside the stated 95 % range
results/step.csv              how often the two volumes, and two halves of one, seem to differ
results/step_paired.csv       the step from both volumes at once against that from each alone, draw by draw
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import synthetic  # noqa: E402
import truth  # noqa: E402
from seismograms import moment_tensor  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEYS = ["strike", "dip", "rake"]
BY = ["source", "stations", "grades", "way"]
ALL = pd.concat([truth.events(d).assign(draw=d) for d in range(1, case.DRAWS + 1)]).set_index(["draw", "event"])


def write(table, name):
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4g")
    print(f"\n{name}\n{table.round(2).to_string(index=False)}", flush=True)


def true(table):
    return ALL.loc[pd.MultiIndex.from_frame(table[["draw", "event"]])].reset_index(drop=True)


# --- The mechanisms -------------------------------------------------------------------------------
found, tensors = pd.read_parquet(RESULTS / "mechanisms.parquet"), pd.read_parquet(RESULTS / "tensors.parquet")
for t in (found, tensors):
    t["error"] = angles.kagan(t[KEYS].T.to_numpy(), true(t)[KEYS].T.to_numpy())
    t["large"] = true(t).mw.notna().to_numpy()
rows = []


def summary(label, g, events):
    rows.append(label | dict(of=events, found=len(g), share=len(g) / events, median=g.error.median(), worst_tenth=g.error.quantile(0.9),
                             over_30=(g.error > 30).mean() if len(g) else np.nan))


for (stations, way), g in found.groupby(["stations", "way"], sort=False):
    label = dict(events="all", stations=stations, way=way)
    every = case.DRAWS * len(case.VOLUMES) * case.EVENTS_EACH
    summary(label | dict(grades="all"), g, every)
    summary(label | dict(grades="A and B"), g[g.quality.isin(["A", "B"])], every)
    for q in "ABCD":
        summary(label | dict(grades=q), g[g.quality == q], every)
every = case.TENSOR_DRAWS * len(case.VOLUMES) * case.LARGEST_EACH
for (stations, way), g in pd.concat([found[found.large & (found.draw <= case.TENSOR_DRAWS)], tensors]).groupby(["stations", "way"], sort=False):
    summary(dict(events="largest", stations=stations, way=way, grades="all"), g, every)
write(pd.DataFrame(rows), "mechanisms")

rows = []
f = found.set_index(["draw", "event"])
for one, other in ((("polarities", 12), ("ratios", 12)), (("polarities", 30), ("ratios", 30)), (("polarities", 12), ("polarities", 30)), (("ratios", 12), ("ratios", 30))):
    a, b = (f[(f.way == way) & (f.stations == n)].error for way, n in (one, other))
    both = pd.concat([a, b], axis=1, join="inner", keys=["one", "other"])
    rows.append(dict(one=f"{one[0]}, {one[1]}", other=f"{other[0]}, {other[1]}", found_one=len(a), found_other=len(b), found_both=len(both),
                     median_one=both.one.median(), median_other=both.other.median(), median_change=(both.other - both.one).median(), better=(both.other < both.one).mean()))
write(pd.DataFrame(rows), "paired")

# --- Their stated errors, each by its own definition ------------------------------------------------
stated = []
f = found.assign(what="fault plane", actual=angles.to_true_plane(found[KEYS].T.to_numpy(), true(found)[KEYS].T.to_numpy()),
                 stated=found.plane_uncertainty)
stated.append(f)
e = true(tensors)
unit = np.array([moment_tensor(*m) for m in e[KEYS].to_numpy()]) * (10 ** (1.5 * e.mw + 9.1)).to_numpy()[:, None, None]
#: QuakeML's axes are up, south and east; `moment_tensor` has north, east and down
elements = dict(m_rr=unit[:, 2, 2], m_tt=unit[:, 0, 0], m_pp=unit[:, 1, 1], m_rt=unit[:, 0, 2], m_rp=-unit[:, 1, 2], m_tp=-unit[:, 0, 1])
for name, value in elements.items():
    stated.append(tensors.assign(what="tensor elements", actual=np.abs(tensors[name] - value), stated=tensors[f"{name}_error"]))
stated.append(tensors.assign(what="depth", actual=np.abs(tensors.depth - e.depth), stated=tensors.depth_error))
stated.append(tensors.assign(what="Mw", actual=np.abs(tensors.mw - e.mw), stated=tensors.mw_error))
stated.append(tensors.assign(what="angle to the truth", actual=tensors.error, stated=tensors.bootstrap_kagan))
stated = pd.concat(stated, ignore_index=True)
stated = stated[stated.stated.notna()].reset_index(drop=True)  # with its defaults ISOLA states no errors of the tensor: 07_stated_errors.py
stated["ratio"] = stated.actual / stated.stated
stated["event"] = stated.draw  # the events of a draw count together: they share its stations and their errors
middle = stated.groupby(["what", "way", "stations"], sort=False)[["actual", "stated"]].median().reset_index()
write(synthetic.coverage(stated, "ratio", ["what", "way", "stations"]).rename(columns=dict(stated="number"))
      .merge(middle.rename(columns=dict(actual="median_actual", stated="median_stated"))), "mechanism_errors")

# --- The stress -----------------------------------------------------------------------------------
stress, halves = pd.read_csv(RESULTS / "stress.csv"), pd.read_csv(RESULTS / "halves.csv")
towards = stress.volume.map(case.VOLUMES.set_index("volume").shmax)
stress["shmax_error"] = angles.turned(stress.shmax_azimuth, towards)
stress["s1_error"] = angles.between(angles.directions(stress.s1_azimuth, stress.s1_plunge), angles.directions(towards, 0.0 * towards))
stress["phi_error"] = stress.phi - case.PHI


def accuracy(g):
    ok = g[g.shmax_error.notna()]
    return pd.Series(dict(volumes=len(g), found=len(ok), mechanisms=g.mechanisms.median(),
                          shmax_median=ok.shmax_error.abs().median(), shmax_worst_tenth=ok.shmax_error.abs().quantile(0.9),
                          s1_median=ok.s1_error.median(), s1_worst_tenth=ok.s1_error.quantile(0.9),
                          phi_mean=ok.phi.mean(), phi_median=ok.phi_error.abs().median(), phi_worst_tenth=ok.phi_error.abs().quantile(0.9)))


write(stress.groupby(BY, sort=False)[stress.columns.tolist()].apply(accuracy).reset_index(), "stress_accuracy")
inside = []
for what in ("shmax", "s1", "phi"):  # the two volumes of a draw count together: they share its stations
    t = stress.assign(event=stress.draw, ratio=stress[f"{what}_error"].abs() / stress[f"{what}_uncertainty"], what=what)
    middle = t.groupby(BY, sort=False)[f"{what}_uncertainty"].median().rename("median_stated").reset_index()
    inside.append(synthetic.coverage(t, "ratio", ["what", *BY]).rename(columns=dict(stated="number")).merge(middle))
write(pd.concat(inside, ignore_index=True).drop(columns="needed"), "stress_errors")  # `needed` is for ranges of 68 %; these are of 95 %


def apart(table, one, other):
    """Pairs of stated directions: the difference, and whether their ranges stay apart."""
    keys = [c for c in ("draw", *BY, "volume") if c != one]
    pairs = table.pivot(index=keys, columns=one, values=["shmax_azimuth", "shmax_uncertainty"]).dropna()
    a, b = other
    turn = angles.turned(pairs["shmax_azimuth", b].to_numpy(), pairs["shmax_azimuth", a].to_numpy())
    return pairs.reset_index()[keys].droplevel(1, axis=1).assign(turn=turn, seen=np.abs(turn) > pairs["shmax_uncertainty"].sum(axis=1).to_numpy())


volumes = apart(stress, "volume", ("west", "east"))
steps = volumes.pivot(index=["draw", "source", "stations", "grades"], columns="way", values="turn").abs().dropna().reset_index()
steps["smaller"] = steps.default - steps.field
steps = steps.groupby(["source", "stations", "grades"], sort=False).agg(draws=("smaller", "size"), alone=("default", "median"), at_once=("field", "median"), median_smaller=("smaller", "median"),
                                                                        draws_smaller=("smaller", lambda d: (d > 0).sum())).reset_index()
write(steps, "step_paired")
seen = []
for what, pairs in (("two volumes", volumes), ("two halves", apart(halves, "half", (0, 1)))):
    g = pairs.groupby(BY, sort=False)
    seen.append(g.agg(pairs=("seen", "size"), seen=("seen", "sum"), share=("seen", "mean"), median_turn=("turn", lambda t: t.abs().median())).reset_index().assign(what=what))
seen = stress[BY].drop_duplicates().merge(pd.concat(seen, ignore_index=True), on=BY).sort_values("what", ascending=False, kind="stable")
write(seen[["what", *BY, "pairs", "seen", "share", "median_turn"]], "step")
