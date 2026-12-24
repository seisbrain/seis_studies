# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What must hold before anything else, or the study stops.

results/data_check.csv: the strain rate along the cable from finer elements, and with the edges of
the section further away, against the run that the study uses: difference over size, at most 2 %.
results/baseline.csv: over flat layers and without noise the curves are the exact ones, within 3 %.
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import observed  # noqa: E402

observe = import_module("02_observe")
RESULTS = Path(__file__).resolve().parents[1] / "results"
ALLOWED = {"data": 2.0, "curve": 3.0}  # %


def size(records):
    return np.sqrt((records**2).mean(-1))


def data_check():
    rows = []
    _, ends, _ = observe.places(None)
    for variant in ("finer", "wider"):
        for source in (next(iter(case.BLOWS)), list(case.EVENTS)[1]):
            used, other = (observe.strain_rate("both", *observe.motion("both", source, v), ends) for v in ("", variant))
            off = 100 * size(used - other) / size(other)
            rows.append(dict(check=variant, source=source, channels=len(off), median=np.median(off),
                             worst_tenth=np.quantile(off, 0.9), largest=off.max(), allowed=ALLOWED["data"]))
    return pd.DataFrame(rows)


def one(name, length, start):
    records = observed.Records(name, "clean")
    curve, given = observed.caught(lambda: observed.curve(records, start, start + length))
    return curve.assign(ground=name, window=length, x=start + length / 2, warnings=" ".join(given))


def baseline():
    jobs = [(name, w, a) for name in ("flat", "layer") for w in case.WINDOWS
            for a in np.arange(0, case.CABLE["length"] - w + 1, case.MOVED)]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        found = pd.concat(pool.map(one, *zip(*jobs)))
    true = pd.read_csv(RESULTS / "true_curves.csv").query("mode == 0")
    rows = []
    for name, w in itertools.product(("flat", "layer"), case.WINDOWS):
        g = found[(found.ground == name) & (found.window == w)]
        if g.empty:  # all waves over rock are longer than a third of a short stretch
            rows.append(dict(ground=name, window=w, stretches=0, velocities=0, allowed=ALLOWED["curve"]))
            continue
        t = true[(true.ground == name) & (true.x == g.x.iloc[0])]
        off = 100 * np.abs(g.velocity / np.interp(1 / g.period, t.frequency, t.velocity) - 1)
        wave = g.velocity * g.period
        rows.append(dict(ground=name, window=w, stretches=g.x.nunique(), velocities=len(g), shortest_wave=wave.min(),
                         longest_wave=wave.max(), median=off.median(), worst_tenth=off.quantile(0.9), largest=off.max(),
                         allowed=ALLOWED["curve"]))
    return pd.DataFrame(rows)


def main():
    checks, base = data_check(), baseline()
    checks.round(3).to_csv(RESULTS / "data_check.csv", index=False)
    base.round(3).to_csv(RESULTS / "baseline.csv", index=False)
    print(checks.round(2).to_string(index=False), base.round(2).to_string(index=False), sep="\n")
    if (checks["median"] > checks.allowed).any() or (base["median"] > base.allowed).any():
        sys.exit("the baseline does not hold: no use in going on")


if __name__ == "__main__":
    main()
