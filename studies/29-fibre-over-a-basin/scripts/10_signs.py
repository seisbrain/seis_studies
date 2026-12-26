# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Could the user have seen that a curve is of the wrong wave? Six signs, none of which needs the truth.

warning     `pick_dispersion` gave a PoorFitWarning
inversion   `invert_dispersion` gave one for the profile from the curve
ends        the blows of the other end of the cable give a curve more than APART away
inside      the same for the blow on the soft ground
neighbour   the curve of the next stretch, 50 m on, is more than JUMP times as fast, or as slow
second      the profile, whose curve is taken for that of the slowest mode, has a second mode too: the
            image has less than HEIGHT along it

Two curves are compared at the frequencies that both have: the median of their ratio there. One curve
may cover other frequencies than the other, and the velocity depends on the frequency, so medians of
whole curves say nothing. With fewer than COMMON frequencies in both they are not compared; that is the
number of velocities below which 05_measure.py tries no inversion, and it was set before this comparison
was first run. APART, JUMP, HEIGHT and WRONG are round numbers from a look at these same records:
exploratory limits, not tested ones.

A sign that cannot be asked, for want of a second curve or a profile, is left empty. A curve is
of the wrong wave if its median is more than WRONG off the truth; in a pair, at the common frequencies.

Reads data/{curves,profiles}.csv, data/observed/ and results/{stretches,true_curves}.csv. Writes
results/signs.csv (each ground, draw and stretch), results/sign_counts.csv and results/sign_ends.csv (pairs
of curves of one stretch: how many have too few common frequencies, how many differ, and in how many of
those one is wrong and the slower one right; and how many stretches these are when draws, and stretches
that share cable, are not counted). Its rows with least = 1 count all pairs with any common frequency.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402
import observed  # noqa: E402
from seis import surface  # noqa: E402
from seis.core import earth  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
APART, JUMP, HEIGHT, WRONG = 0.1, 1.5, 0.5, 20.0
COMMON = 5  # frequencies
SIGNS = ["warning", "inversion", "ends", "inside", "neighbour", "second"]


def apart(g):
    """How many of these stretches of cable there are, the draws not counted; the most that share no
    cable, both lengths together, each ground for itself; and the same with all grounds on one cable."""
    places = g[["ground", "window", "x"]].drop_duplicates()

    def alone(h):
        count, last = 0, -np.inf
        for start, end in sorted(zip(h.x - h.window / 2, h.x + h.window / 2), key=lambda t: t[1]):
            if start >= last:
                count, last = count + 1, end
        return count

    return len(places), sum(alone(h) for _, h in places.groupby("ground")), alone(places)


def compare(c, other):
    """Two curves at the frequencies of both: how many, the ratio of the other to this, and how far off each is."""
    both = c.merge(other, on="frequency", suffixes=("", "_other"))
    return len(both), (both.velocity_other / both.velocity).median(), both.off.median(), both.off_other.median()


def second_mode(records, start, end, profile):
    """The median height of the image along the second mode of the profile."""
    vp = earth.vp_from_vs(profile.vs.to_numpy())
    model = profile[["depth_min", "vs"]].assign(vp=vp, density=earth.density_from_vp(vp))
    images = observed.images(records, start, end)
    f = images[0].get_array("frequency")
    image = np.mean([i.data for i in images], axis=0)
    mode = surface.dispersion(model, np.sort(1 / f), n_modes=2).query("velocity_type == 'phase' and mode == 1").dropna()
    if mode.empty:
        return np.nan
    speeds = images[0].get_array("velocity")
    column = np.searchsorted(f, 1 / mode.period.to_numpy() - 1e-9).clip(0, len(f) - 1)
    row = np.abs(speeds[:, None] - mode.velocity.to_numpy()).argmin(0)
    return float(np.median(image[row, column]))


def one(name, draw, curves, profiles, stretches):
    records = observed.Records(name, draw)
    found = {k: c[["frequency", "velocity", "off"]] for k, c in curves.groupby(["blows", "window", "x"])}
    warned = stretches[stretches.blows == "near"].set_index(["window", "x"]).curve_warnings.fillna("")
    poor = stretches[stretches.blows == "near"].set_index(["window", "x"]).profile_warnings.fillna("")
    rows = []
    for (_, w, x), c in ((k, c) for k, c in found.items() if k[0] == "near"):
        row = dict(ground=name, draw=draw, window=w, x=x, off=c.off.median(), warning="PoorFit" in warned[w, x])
        for sign, blows in (("ends", "far"), ("inside", "inside")):
            row[sign] = np.nan
            if (blows, w, x) in found:
                other = found[blows, w, x]
                n, ratio, off, other_off = compare(c, other)
                row |= {f"common_{sign}": n, f"ratio_{sign}": ratio, f"off_{sign}": off, f"other_off_{sign}": other_off,
                        f"slower_off_{sign}": off if ratio > 1 else other_off, f"other_whole_off_{sign}": other.off.median()}
                row[sign] = abs(ratio - 1) > APART if n >= COMMON else np.nan
        beside = [compare(c, found["near", w, x + step])[:2] for step in (-case.MOVED, case.MOVED) if ("near", w, x + step) in found]
        beside = [max(b, 1 / b) for n, b in beside if n >= COMMON]
        row["neighbour"] = max(beside) > JUMP if beside else np.nan
        p = profiles[(profiles.window == w) & (profiles.x == x) & (profiles.blows == "near")]
        height = second_mode(records, x - w / 2, x + w / 2, p) if len(p) else np.nan
        row["inversion"] = "PoorFit" in poor[w, x] if len(p) else np.nan
        rows.append(row | dict(height=height, second=np.nan if np.isnan(height) else height < HEIGHT))
    return rows


def main():
    curves, true = pd.read_csv(STUDY / "data" / "curves.csv"), pd.read_csv(STUDY / "results" / "true_curves.csv")
    for (name, x), i in curves.groupby(["ground", "x"]).groups.items():
        t = true[(true.ground == name) & (true.x == x) & (true["mode"] == 0)]
        curves.loc[i, "off"] = 100 * (curves.loc[i, "velocity"] / np.interp(1 / curves.loc[i, "period"], t.frequency, t.velocity) - 1)
    curves["frequency"] = (1 / curves.period).round(3)  # those of the image, the same for all
    profiles, stretches = pd.read_csv(STUDY / "data" / "profiles.csv"), pd.read_csv(STUDY / "results" / "stretches.csv")
    parts = [{k: g for k, g in t.groupby(["ground", "draw"])} for t in (curves, profiles, stretches)]
    keys = list(parts[0])
    with ProcessPoolExecutor(case.WORKERS) as pool:
        rows = pool.map(one, *zip(*keys), *[[p.get(k, p[keys[0]].iloc[:0]) for k in keys] for p in parts])
        out = pd.DataFrame([r for some in rows for r in some])
    out["wrong"] = out.off.abs() > WRONG
    # where the middle of the stretch is at the edge itself both sides are true
    soft = np.array([float(ground.soft_depth(n, x)) for n, x in zip(out.ground, out.x)])
    out["over"] = np.where(soft > 0, "soft", "rock")
    out.round(2).to_csv(STUDY / "results" / "signs.csv", index=False)
    counts = []
    for key, g in out.groupby(["ground", "window", "wrong"]):
        row = dict(zip(("ground", "window", "wrong"), key), curves=len(g))
        for s in SIGNS:
            row |= {f"{s}_asked": int(g[s].notna().sum()), f"{s}_seen": int((g[s] == True).sum())}  # noqa: E712
        counts.append(row)
    counts = pd.DataFrame(counts)
    pairs = []
    for sign, least in (("ends", COMMON), ("inside", COMMON), ("ends", 1), ("inside", 1)):
        have = out[out[f"common_{sign}"].notna()]
        for name, g in [*have.groupby("ground"), ("all", have)]:
            few = g[f"common_{sign}"] < least
            lost, g = g[few], g[~few]
            lost_wrong = (lost.off.abs() > WRONG).astype(int) + (lost[f"other_whole_off_{sign}"].abs() > WRONG)
            first, second, slower = (g[f"{c}_{sign}"].abs() <= WRONG for c in ("off", "other_off", "slower_off"))
            differ = (g[f"ratio_{sign}"] - 1).abs() > APART
            row = dict(sign=sign, least=least, ground=name, two_curves=len(few), too_few=len(lost), too_few_one_wrong=(lost_wrong == 1).sum(),
                       too_few_both_wrong=(lost_wrong == 2).sum(), pairs=len(g), differ=differ.sum(),
                       one_wrong=(differ & (first != second)).sum(), both_wrong=(differ & ~first & ~second).sum(),
                       both_right=(differ & first & second).sum(), slower_right=(differ & slower).sum(),
                       agree=(~differ).sum(), agree_both_right=(~differ & first & second).sum())
            for which, h in (("", g), ("differ_", g[differ])):
                row |= {which + k: v for k, v in zip(("stretches", "stretches_apart", "stretches_apart_one_cable"), apart(h))}
            pairs.append(row)
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(STUDY / "results" / "sign_ends.csv", index=False)
    print(pairs.to_string(index=False))
    counts.to_csv(STUDY / "results" / "sign_counts.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
