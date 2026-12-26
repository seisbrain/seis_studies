# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How far off the curves and profiles along the cable are, by distance from the edge of the basin.

The truth of a stretch is the ground right below its middle. Reads data/{curves,profiles}.csv and
results/{stretches,true_curves}.csv. Writes, with errors in %:

results/curve_errors.csv     each ground, window and place: velocities, median error with sign, median
                             and worst tenth of the size, stated error, share of truths inside it
results/profile_errors.csv   the same of the S velocity of the layers, and of the depth of the soft ground
results/by_distance.csv      both, by where the stretch lies and which way the waves ran
results/first_table.csv      the first table of the page: the curves alone, on four grounds
results/modes.csv            the same picks against the curves of the lowest three modes: how close to each, and
                             how many lie between the second and the third, or above the third
results/profile_ends.csv     profiles of 400 m of cable over the full depth of soft ground: where they end, and
                             where the S velocity is first 1.5 times that of the top
results/same_stretch.csv     where two or three of the blows (beyond the left end, beyond the right end, on the
                             soft ground) gave a curve of one stretch in one draw, and the errors in these pairs

results/station_misses.csv   how many of the stations' depths (06_stations.py) are more than 20 % off

A truth is inside the stated error if the two differ by no more than it, all in m/s.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS, DATA = STUDY / "results", STUDY / "data"
KEY = ["ground", "blows", "window", "x"]
MODES = 6
TOP = 30.0  # m: does a profile reach so deep?
COMMON = 5  # frequencies that two curves need, as in 10_signs.py


def where(window, x):
    """The part of the cable that a stretch with its middle at x covers, on the grounds with the basin
    (the same names serve the others, for comparison)."""
    a, b = x - window / 2, x + window / 2
    steep, gentle, floor_ends = case.EDGES["steep"], case.EDGES["gentle"], case.BASIN.x.iloc[2]
    if a < steep < b:
        return "steep edge inside"
    if a < gentle < b:
        return "gentle edge inside"
    if b <= steep or a >= gentle:
        return "rock"
    return "level floor" if b <= floor_ends else "sloping floor"


def layer_means(layers, tops, bottom):
    """S velocity of the truth over each layer of a profile, as travel time."""
    edges = np.r_[tops, bottom]
    z = np.linspace(edges[:-1], edges[1:], 201)
    z = (z[1:] + z[:-1]) / 2
    v = layers.vs.to_numpy()[np.searchsorted(layers.depth_min.to_numpy(), z, side="right") - 1]
    return 1 / (1 / v).mean(0)


def summary(g):
    off = g.off.abs()
    return pd.Series(dict(values=len(g), draws=g.draw.nunique(), bias=g.off.median(), median=off.median(),
                          worst_tenth=off.quantile(0.9), stated=g.stated.median(), inside=100 * g.held.mean()))


def curve_errors():
    curves, true = pd.read_csv(DATA / "curves.csv"), pd.read_csv(RESULTS / "true_curves.csv")
    for (name, x), i in curves.groupby(["ground", "x"]).groups.items():
        for mode in range(MODES):
            t = true[(true.ground == name) & (true.x == x) & (true["mode"] == mode)]
            curves.loc[i, f"true_{mode}"] = np.interp(1 / curves.loc[i, "period"], t.frequency, t.velocity, left=np.nan)
    curves["off"] = 100 * (curves.velocity / curves.true_0 - 1)
    curves["stated"] = 100 * curves.uncertainty / curves.velocity
    curves["held"] = (curves.velocity - curves.true_0).abs() <= curves.uncertainty
    modes = curves[[f"true_{m}" for m in range(MODES)]].to_numpy()
    away = np.abs(curves.velocity.to_numpy()[:, None] / modes - 1)
    curves["higher"] = (curves.off.abs() > 5) & (np.nan_to_num(away[:, 1:], nan=9).min(1) < 0.05)
    return curves


def profile_errors():
    profiles = pd.read_csv(DATA / "profiles.csv")
    parts = []
    for (name, _, _, _, x), p in profiles.groupby(["ground", "draw", "blows", "window", "x"]):
        bottom = 2 * p.depth_min.max() - p.depth_min.iloc[-2]  # the last layer as thick as the one above
        parts.append(p.assign(true=layer_means(ground.layers(name, x), p.depth_min.to_numpy(), bottom)))
    out = pd.concat(parts)
    return out.assign(off=100 * (out.vs / out.true - 1), stated=100 * out.vs_uncertainty / out.vs,
                      held=(out.vs - out.true).abs() <= out.vs_uncertainty)


def heading(t):
    """Which way the waves ran: to the "right" the basin gets thinner, to the "left" thicker."""
    left_half = t.x < case.CABLE["length"] / 2
    right = np.where(t.blows == "near", left_half, ~left_half)
    return np.where(np.where(t.blows == "inside", t.x > next(iter(case.INSIDE.values())), right), "right", "left")


def same_stretch(curves, stretches):
    """How often the blows of two or three places gave a curve of the same stretch in the same draw, and the
    median error of each in these pairs, at the frequencies of both."""
    way = dict(right="left end", left="right end")  # the waves run right from the left end
    curves, stretches = (t[t.ground.isin(["basin", "both"])] for t in (curves, stretches))
    curves, stretches = (t.assign(way=np.where(t.blows == "inside", "soft ground", t.heading.map(way))) for t in (curves, stretches))
    rows = []
    for at, g in stretches.groupby(["ground", "window", "part"]):
        c = curves[(curves.ground == at[0]) & (curves.window == at[1]) & (curves.part == at[2])]
        c = c.assign(frequency=(1 / c.period).round(3))
        ways = c.groupby(["draw", "x"]).way.agg(set)
        row = dict(zip(("ground", "window", "part"), at), cases=len(g[["draw", "x"]].drop_duplicates()),
                   can_soft_ground=int((g.way == "soft ground").sum()))
        row |= {f"curve_{w.replace(' ', '_')}": sum(w in s for s in ways) for w in ("left end", "right end", "soft ground")}
        row |= dict(two_or_more=sum(len(s) > 1 for s in ways), all_three=sum(len(s) == 3 for s in ways))
        for a, b in (("left end", "right end"), ("left end", "soft ground"), ("right end", "soft ground")):
            two = c[c.way == a].merge(c[c.way == b], on=["draw", "x", "frequency"], suffixes=("_a", "_b"))
            two = two.groupby(["draw", "x"]).agg(n=("off_a", "size"), a=("off_a", "median"), b=("off_b", "median"))
            two = two[two.n >= COMMON]
            name = f"{a}+{b}".replace(" ", "_")
            row |= {name: sum({a, b} <= s for s in ways), f"{name}_compared": len(two),
                    f"{name}_first_off": two.a.abs().median(), f"{name}_second_off": two.b.abs().median()}
        rows.append(row)
    return pd.DataFrame(rows)


def modes(curves):
    """How far the picks over soft ground lie from each of the lowest three modes, median of the size in %."""
    rows = []
    for key, g in curves[curves.ground.isin(["basin", "both", "layer"])].groupby(["ground", "struck", "window", "heading", "part"]):
        off = {f"off_mode_{m}": 100 * (g.velocity / g[f"true_{m}"] - 1).abs().median() for m in range(3)}
        near = {f"within_5_of_mode_{m}": 100 * ((g.velocity / g[f"true_{m}"] - 1).abs() < 0.05).mean() for m in range(3)}
        above = dict(between_1_and_2=100 * ((g.velocity >= g.true_1) & (g.velocity <= g.true_2)).mean(), above_2=100 * (g.velocity > g.true_2).mean())
        rows.append(dict(zip(("ground", "struck", "window", "heading", "part"), key), values=len(g), **off, **near, **above))
    return pd.DataFrame(rows)


def first_table(curves):
    """Median error and median stated error of the curves, all velocities of a row together."""
    c = curves[curves.ground != "both"]
    basin = c.ground == "basin"
    c = c.assign(over=c.part.where(basin, "all"), struck=np.where(basin & (c.struck == "beyond the ends"), "beyond the " + c.heading.map(
        dict(right="steep side", left="thin end")), c.struck))
    out = c.groupby(["ground", "over", "struck", "window"]).agg(
        velocities=("off", "size"), median=("off", lambda off: off.abs().median()), stated=("stated", "median"))
    return out.reset_index()


def profile_ends(stretches):
    s = stretches[(stretches.window == 400) & stretches.deepest.notna()]
    s = s[((s.ground == "layer") & (s.blows == "near")) | ((s.blows == "inside") & (s.part == "level floor"))]
    s = s.assign(ends=pd.cut(s.deepest, [0, 55, 60, 65, 70]).astype(str))
    s = pd.concat([s, s.assign(ends="all")])
    return s.groupby(["ground", "blows", "ends"]).agg(
        profiles=("deepest", "size"), end=("deepest", "median"), end_least=("deepest", "min"), end_most=("deepest", "max"),
        faster=("soft_depth_1_5", "count"), faster_from=("soft_depth_1_5", "median"), faster_from_least=("soft_depth_1_5", "min"),
        faster_from_most=("soft_depth_1_5", "max"), floor=("true_depth", "first")).reset_index()


def station_misses():
    """The stations' depths against the floor below them, of the grounds with the basin: how many are more than
    20 % off, and in how many cases the peak itself is another one (its frequency over 1.5 times from the median)."""
    s = pd.read_csv(RESULTS / "station_depths.csv").query("ground in ('basin', 'both')")
    away = s.frequency / s.groupby(["ground", "x"]).frequency.transform("median")
    other = (np.maximum(away, 1 / away) > 1.5) | s.frequency.isna()
    true = np.array([float(ground.soft_depth(n, x)) for n, x in zip(s.ground, s.x)])
    rows = []
    for name, i in s.groupby("ground").groups.items():
        for column in [c for c in s if c.startswith(("depth_near", "depth_inside"))]:
            off = 100 * (s[column] / true - 1).loc[i]
            rows.append(dict(ground=name, depth=column, cases=len(i), other_peak=int(other[i].sum()), beyond_20=int((off.abs() > 20).sum()),
                             beyond_20_with_the_right_peak=int((off.abs() > 20)[~other[i]].sum()), median=off.median()))
    return pd.DataFrame(rows)


def main():
    curves, profiles = curve_errors(), profile_errors()
    c = curves.groupby(KEY)[curves.columns].apply(summary).reset_index()
    c = c.merge((100 * curves.groupby(KEY).higher.mean()).rename("on_higher_mode").reset_index())
    c.round(2).to_csv(RESULTS / "curve_errors.csv", index=False)

    p = profiles.groupby(KEY)[profiles.columns].apply(summary).reset_index()
    s = pd.read_csv(RESULTS / "stretches.csv")
    s["true_depth"] = [float(ground.soft_depth(n, x)) for n, x in zip(s.ground, s.x)]
    s["depth_off"] = 100 * (s.soft_depth / s.true_depth.where(s.true_depth > 0) - 1)
    d = s.groupby(KEY).agg(draws_all=("draw", "size"), deepest=("deepest", "median"), true_depth=("true_depth", "first"),
                           depth_found=("soft_depth", "count"), depth=("soft_depth", "median"),
                           depth_off=("depth_off", "median"),
                           warned=("profile_warnings", lambda w: w.fillna("").str.contains("PoorFit").sum()))
    d.reset_index().merge(p, how="left").round(2).to_csv(RESULTS / "profile_errors.csv", index=False)

    rows = []
    for t in (curves, profiles, s):
        t["part"] = [where(w, x) for w, x in zip(t.window, t.x)]
        t["heading"] = heading(t)
        t["struck"] = np.where(t.blows == "inside", "in the basin", "beyond the ends")
    by = ["ground", "struck", "window", "heading", "part"]
    picks, layers = dict(iter(curves.groupby(by))), dict(iter(profiles.groupby(by)))
    for key, rest in s.groupby(by, sort=False):
        row = dict(zip(by, key), stretches=rest.x.nunique(), with_curve=100 * (rest.velocities > 0).mean())
        for what, g in (("curve", picks.get(key, ())), ("vs", layers.get(key, ()))):
            if what == "curve" and len(g):
                row["on_higher_mode"] = 100 * g.higher.mean()
            if len(g):
                row |= {f"{what}_{k}": v for k, v in summary(g).items() if k not in ("values", "draws")}
        if (rest.true_depth > 0).any():
            soft = rest[rest.true_depth > 0]
            row |= dict(depth_found=100 * soft.soft_depth.notna().mean(), depth_median=soft.depth_off.abs().median(),
                        depth_bias=soft.depth_off.median())
        reach = rest.deepest.dropna()
        row |= dict(profiles=len(reach), reach=reach.median(), short_of_30=int((reach < TOP).sum()))
        rows.append(row)
    same_stretch(curves, s).round(2).to_csv(RESULTS / "same_stretch.csv", index=False)
    modes(curves).round(1).to_csv(RESULTS / "modes.csv", index=False)
    first_table(curves).round(3).to_csv(RESULTS / "first_table.csv", index=False)
    station_misses().round(1).to_csv(RESULTS / "station_misses.csv", index=False)
    profile_ends(s).round(2).to_csv(RESULTS / "profile_ends.csv", index=False)
    table = pd.DataFrame(rows)
    table.round(2).to_csv(RESULTS / "by_distance.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
