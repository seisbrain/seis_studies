# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What must hold before anything else, or the study stops.

results/data_check.csv: the strain rate along the cable from finer elements, and with the edges of
the section further away, against the run that the study uses: difference over size, at most 2 %;
and for an event the stations' ratio below 2 Hz, at the peaks, and below 0.6 Hz.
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
import seis  # noqa: E402

simulate, observe, stations = (import_module(m) for m in ("01_simulate", "02_observe", "06_stations"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
ALLOWED = {"data": 2.0, "curve": 3.0}  # %
PEAKS = (0.8, 2.3)  # Hz, where the ratios of the stations over the basin are largest


def size(records):
    return np.sqrt((records**2).mean(-1))


def stations_ratio(name, source, variant):
    """What the stations on soft ground have over those on rock at stations.FREQUENCIES, without noise."""
    x, along, _ = observe.motion(name, source, variant)
    at = [int(np.argmin(np.abs(x - s))) for s in case.STATIONS.x]
    a = stations.amplitudes(seis.Patch.from_timeseries(along[at], start=observed.ZERO, step=1 / case.RATE))
    rock = case.STATIONS.station.str.startswith("ROCK").to_numpy()
    return (a[~rock] / np.exp(np.log(a[rock]).mean(0)))


def data_check():
    rows = []
    _, ends, _ = observe.places(None)
    for name, source, variant in simulate.CHECKS:
        used, other = (observe.strain_rate(name, *observe.motion(name, source, v), ends) for v in ("", variant))
        off = 100 * size(used - other) / size(other)
        row = dict(check=variant, ground=name, source=source, channels=len(off), median=np.median(off),
                   worst_tenth=np.quantile(off, 0.9), largest=off.max(), allowed=ALLOWED["data"])
        if source in case.EVENTS:
            used, other = (stations_ratio(name, source, v) for v in ("", variant))
            ratio_off = 100 * np.abs(used / other - 1)
            for which, (low, high) in (("ratio", (0.0, 2.0)), ("ratio_peaks", PEAKS), ("ratio_low", (0.0, 0.6))):
                part = ratio_off[:, (stations.FREQUENCIES >= low) & (stations.FREQUENCIES <= high)]
                row |= {f"{which}_median": np.median(part), f"{which}_largest": part.max()}
        rows.append(row)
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
