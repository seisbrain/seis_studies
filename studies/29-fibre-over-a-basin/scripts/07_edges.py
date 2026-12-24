# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Where the basin ends: the waves of a blow that run on, and those that an edge sends back.

`dft` over distance and time parts the two by the sign of the wavenumber, `idft` brings each back.
On the near side of an edge there are waves sent back, beyond it hardly any: the edge is where
their share falls most over FAR metres, if it falls to a third or less. The blows of each end of the
cable find the first edge on their way. Channels that are much noisier than the others before the blow
lie loose, and no edge is looked for within FAR of them.

Reads data/observed/ only, but for the distance to the true edges at the end. Writes
results/edges.csv: a row for each ground, draw and end of the cable.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import observed  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FAR = 50.0  # m, on each side of a place
LEAST = 3.0  # by this factor the share must fall
MARGIN = 100.0  # m, from the ends of the cable, where the transform is wrong
BAND = (1.0, 10.0)  # Hz
QUIET = 0.5  # s: up to so long before the blow there is noise alone
LOOSE = 3.0  # times the noise of the median channel


def share(patch, rightwards):
    """How strong the waves are that come back, over those that run on, at each place."""
    step = case.CABLE["spacing"]
    x = np.arange(np.ceil(patch.get_array("distance")[0] / step), np.floor(patch.get_array("distance")[-1] / step) + 1) * step
    spectrum = patch.interpolate(distance=x).dft(("distance", "time"))
    k, f = spectrum.get_array("ft_distance")[:, None], spectrum.get_array("ft_time")[None]
    heard = (np.abs(f) > BAND[0]) & (np.abs(f) < BAND[1])
    sizes = []
    for sign in (1, -1) if rightwards else (-1, 1):  # a wave to the right has k and f of opposite signs
        part = spectrum.update(data=spectrum.data * (heard & (sign * k * f > 0))).idft()
        sizes.append(np.sqrt((np.real(part.data) ** 2).mean(1)))
    first, last = patch.get_array("time")[0], observed.ZERO - np.timedelta64(round(QUIET * 1e9), "ns")
    noise = np.interp(x, patch.get_array("distance"), patch.select(time=(first, last)).data.std(1))
    return x, np.where(noise < LOOSE * np.median(noise), sizes[0] / sizes[1], np.nan)


def fall(x, ratio, rightwards):
    """The place where the share falls most on the way, and by what factor."""
    n, log = round(FAR / case.CABLE["spacing"]), np.log(ratio)
    at = np.arange(n, len(x) - n)
    before = np.array([np.median(log[i - n:i]) for i in at])
    after = np.array([np.median(log[i + 1:i + 1 + n]) for i in at])
    drop = (before - after) * (1 if rightwards else -1)
    drop[np.isnan(drop) | (x[at] < MARGIN) | (x[at] > case.CABLE["length"] - MARGIN)] = -np.inf
    # where the median over FAR falls by most, the step itself is where neighbours differ most
    i = at[drop.argmax()]
    near = np.arange(i - n, i + n)
    step = (log[near] - log[near + 1]) * (1 if rightwards else -1)
    return (x[near[np.nanargmax(step)]] + x[near[np.nanargmax(step)] + 1]) / 2, np.exp(drop.max())


def one(name, draw):
    records, rows = observed.Records(name, draw), []
    for end in ("left", "right"):
        blows = [b for b, x in case.BLOWS.items() if (x < 0) == (end == "left")]
        both = [share(records.cable(b), end == "left") for b in blows]
        place, factor = fall(both[0][0], np.exp(np.mean([np.log(r) for _, r in both], axis=0)), end == "left")
        rows.append(dict(ground=name, draw=draw, blows=end, place=place, factor=factor, found=factor >= LEAST))
    return rows


def main():
    jobs = [(name, draw) for name in case.GROUNDS for draw in range(case.DRAWS)]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        out = pd.DataFrame([r for rows in pool.map(one, *zip(*jobs)) for r in rows])
    truth = {"left": case.EDGES["steep"], "right": case.EDGES["gentle"]}
    has = out.ground.map(lambda g: case.GROUNDS[g]["soft"] == "basin")
    out["off"] = (out.place - out.blows.map(truth)).where(has)
    out.round(2).to_csv(STUDY / "results" / "edges.csv", index=False)
    print(out.groupby(["ground", "blows"])[["place", "factor", "found", "off"]].agg(["median", "min", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
