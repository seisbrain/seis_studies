# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of every day, and the user's correlations of them.

Writes data/stacks/*.pkl (a list of patches each) and results/days.csv: what each of them is. The
records themselves are not kept: a day of the four stations is made, correlated and dropped.
"""

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("RAYON_NUM_THREADS", "2")  # of seis, in each of the processes
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import noise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASES = ("before", "sizes", "layer", "year", "trap")


def plan():
    """A row for each day: the case, the change everywhere, whether the layer changed, and `fall`."""
    rows = [dict(case="before", day=d) for d in range(case.BEFORE)]
    rows += [dict(case="sizes", day=d, size=s, change=s * (-1) ** d) for s in (0.0, *case.SIZES) for d in range(case.DRAWS)]
    rows += [dict(case="layer", day=d, layer=case.LAYER) for d in range(case.DRAWS)]
    rows += [dict(case="year", day=d, change=float(case.year(d))) for d in range(case.DAYS)]
    rows += [dict(case="trap", day=d, fall=float(case.fall(d, True))) for d in range(case.DAYS)]
    table = pd.DataFrame(rows)
    table["fall"] = table.fall.fillna(case.NOISE["fall"])
    return table.fillna(0.0)


def one(row):
    true = noise.stretched(np.load(ROOT / "data" / "stacks" / ("layer.npy" if row["layer"] else "as_is.npy")), row["change"])
    records = noise.day(true, row["fall"], CASES.index(row["case"]), round(1e6 * row["size"]), row["day"])
    start = str(np.datetime64("2024-01-01") + row["day"])
    found = {"": measuring.correlated(records, start)}
    if row["case"] == "trap":
        found["_plain"] = measuring.correlated(records, start, whiten=False)
    return found


def main():
    folder = ROOT / "data" / "stacks"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "as_is.npy", noise.correlations())
    np.save(folder / "layer.npy", noise.correlations(case.LAYER))
    days = plan()
    days.to_csv(ROOT / "results" / "days.csv", index=False)
    with ProcessPoolExecutor(case.WORKERS) as pool:
        found = list(pool.map(one, days.to_dict("records"), chunksize=4))
    for name in CASES:
        mine = [f for f, c in zip(found, days.case) if c == name]
        for kind in mine[0]:
            (folder / f"{name}{kind}.pkl").write_bytes(pickle.dumps([f[kind] for f in mine]))


if __name__ == "__main__":
    main()
