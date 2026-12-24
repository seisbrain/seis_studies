# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Could the user have seen that a curve is of the wrong wave? Five signs, none of which needs the truth.

warning     `pick_dispersion` gave a PoorFitWarning
ends        the blows of the other end of the cable give a curve more than APART away
inside      the same for the blow on the soft ground
neighbour   the curve of the next stretch, 50 m on, is more than JUMP times as fast, or as slow
second      the profile, whose curve is taken for that of the slowest mode, has a second mode too: the
            image has less than HEIGHT along it

A sign that cannot be asked, for want of a second curve or a profile, is left empty. The curve is
of the wrong wave if its median is more than WRONG off the truth.

Reads data/{curves,profiles}.csv, data/observed/ and results/{stretches,true_curves}.csv. Writes
results/signs.csv (each ground, draw and stretch), results/sign_counts.csv and results/sign_ends.csv (stretches
with two curves: how many differ, and in how many of those one is wrong and the slower one right; and how
many stretches these are when draws, and stretches that share cable, are not counted).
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
from seis.core import velocity  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
APART, JUMP, HEIGHT, WRONG = 0.1, 1.5, 0.5, 20.0
SIGNS = ["warning", "ends", "inside", "neighbour", "second"]


def apart(g):
    """How many of these stretches of cable there are, the draws not counted, and how many that share no cable."""
    places, alone = 0, 0
    for (_, window), h in g.groupby(["ground", "window"]):
        last = -np.inf
        for x in sorted(h.x.unique()):
            places += 1
            if x - window / 2 >= last:
                alone, last = alone + 1, x + window / 2
    return places, alone


def second_mode(records, start, end, profile):
    """The median height of the image along the second mode of the profile."""
    vp = velocity.vp_from_vs(profile.vs.to_numpy())
    model = profile[["depth", "vs"]].assign(vp=vp, density=velocity.density_from_vp(vp))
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
    middle = curves.groupby(["blows", "window", "x"]).velocity.median()
    other_off = curves.groupby(["blows", "window", "x"]).off.median()
    warned = stretches[stretches.blows == "near"].set_index(["window", "x"]).curve_warnings.fillna("")
    rows = []
    for (w, x), c in curves[curves.blows == "near"].groupby(["window", "x"]):
        v = middle["near", w, x]
        row = dict(ground=name, draw=draw, window=w, x=x, off=c.off.median(), warning="PoorFit" in warned[w, x])
        for sign, blows in (("ends", "far"), ("inside", "inside")):
            other = middle.get((blows, w, x))
            row[sign] = np.nan if other is None else abs(other / v - 1) > APART
            if other is not None:
                row[f"other_off_{sign}"] = other_off[blows, w, x]
                row[f"slower_off_{sign}"] = c.off.median() if v < other else other_off[blows, w, x]
        beside = [middle.get(("near", w, x + step)) for step in (-case.MOVED, case.MOVED)]
        beside = [max(b / v, v / b) for b in beside if b is not None]
        row["neighbour"] = max(beside) > JUMP if beside else np.nan
        p = profiles[(profiles.window == w) & (profiles.x == x) & (profiles.blows == "near")]
        height = second_mode(records, x - w / 2, x + w / 2, p) if len(p) else np.nan
        rows.append(row | dict(height=height, second=np.nan if np.isnan(height) else height < HEIGHT))
    return rows


def main():
    curves, true = pd.read_csv(STUDY / "data" / "curves.csv"), pd.read_csv(STUDY / "results" / "true_curves.csv")
    for (name, x), i in curves.groupby(["ground", "x"]).groups.items():
        t = true[(true.ground == name) & (true.x == x) & (true["mode"] == 0)]
        curves.loc[i, "off"] = 100 * (curves.loc[i, "velocity"] / np.interp(1 / curves.loc[i, "period"], t.frequency, t.velocity) - 1)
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
    for sign in ("ends", "inside"):
        for name, g in out[out[sign].notna()].groupby("ground"):
            first, second, slower = (g[c].abs() <= WRONG for c in ("off", f"other_off_{sign}", f"slower_off_{sign}"))
            differ = g[sign].astype(bool)
            places, differ_places = apart(g), apart(g[differ])
            pairs.append(dict(sign=sign, ground=name, pairs=len(g), stretches=places[0], stretches_apart=places[1],
                              differ_stretches=differ_places[0], differ_apart=differ_places[1], differ=differ.sum(), one_wrong=(differ & (first != second)).sum(),
                              both_wrong=(differ & ~first & ~second).sum(), slower_right=(differ & slower).sum(),
                              agree=(~differ).sum(), agree_both_right=(~differ & first & second).sum()))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(STUDY / "results" / "sign_ends.csv", index=False)
    print(pairs.to_string(index=False))
    counts.to_csv(STUDY / "results" / "sign_counts.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
