# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""dv/v of every day and pair with the four methods. Writes data/measured.parquet.

Beside it results/layer_clean.csv: which part of the change of the top layer they see without any
noise, for a small change and for the one of the study. And results/example.csv: how often
`stretching` finds next to no change where there is none, in the example waveforms of seis; and
results/example_wcc.csv: what `wcc` says there of a change beyond its `max_dvv`.
"""

import os
import pickle
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("RAYON_NUM_THREADS", "4")  # many short calls: more threads only wait for each other
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import noise  # noqa: E402
from seis import dvv, examples  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def stacks(name):
    return pickle.loads((ROOT / "data" / "stacks" / f"{name}.pkl").read_bytes())


def clean():
    changes = (0.0, case.SMALL, case.LAYER)
    days = [measuring.as_patch(noise.correlations(top)) for top in changes]
    rows = []
    for band in (measuring.BROAD, *measuring.OCTAVES):
        t = measuring.measured(days[0], days[1:], band)
        t["change"] = 100 * t.patch.map(dict(enumerate(changes[1:])))
        t["part"] = 100 * t.dvv / t.change
        rows.append(t.groupby(["change", "method"], sort=False).part.mean().reset_index().assign(freqmin=band[0], freqmax=band[1]))
    table = pd.concat(rows).pivot(index=["freqmin", "freqmax", "change"], columns="method", values="part").reset_index()
    table.round(4).to_csv(ROOT / "results" / "layer_clean.csv", index=False)
    print(table.round(3).to_string(index=False))


def example():
    rows = []
    # the band and lags of the guide, and higher frequencies at early lags, with more noise
    for band, lags, longest, much in (((0.5, 2.0), (10.0, 60.0), 80.0, 0.4), ((1.0, 7.0), (2.0, 10.0), 20.0, 1.0)):
        in_band = dict(freqmin=band[0], freqmax=band[1])
        for rate in (20.0, 100.0):
            reference, current = examples.make_dvv_pair(dvv=np.zeros(200), noise=much, sampling_rate=rate, duration=longest, **in_band)
            found = 100 * dvv.stretching(reference, current, lag_window=lags, **in_band).dvv
            rows.append(in_band | dict(lag_from=lags[0], lag_to=lags[1], noise=much, rate=rate, waveforms=len(found), median=found.abs().median(),
                                       scatter=found.std(), near_zero=(found.abs() < 0.0025).sum()))
    table = pd.DataFrame(rows)
    table.round(5).to_csv(ROOT / "results" / "example.csv", index=False)
    print(table.to_string(index=False))

    # `wcc` for changes below and beyond its `max_dvv`
    rows = []
    for change in (0.0, 0.004, 0.02):
        reference, current = examples.make_dvv_pair(dvv=np.full(20, change), noise=0.4)
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            t = dvv.wcc(reference, current, lag_window=(10, 60), window_length=10, max_dvv=0.006)
        rows.append(dict(change=100 * change, waveforms=len(t), median=100 * t.dvv.median(), largest=100 * t.dvv.abs().max(),
                         stated=100 * t.dvv_error.median(), cc=t.cc.median(), status=t.status.max(), warnings=len(given)))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(ROOT / "results" / "example_wcc.csv", index=False)
    print(table.to_string(index=False))


def main():
    before = measuring.stacked(stacks("before"))
    tables, said = [], []

    def add(name, reference, days, band=measuring.BROAD, lags=measuring.LAGS, methods=measuring.METHODS, every=1):
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            t = measuring.measured(reference, days[::every], band, lags, methods)
            t["patch"] *= every
        where = dict(case=name, freqmin=band[0], freqmax=band[1], lag_from=lags[0], lag_to=lags[1])
        said.extend(where | dict(warning=w.category.__name__, text=str(w.message)) for w in given)
        tables.append(t.assign(**where))

    add("sizes", before, stacks("sizes"))
    add("sizes", before, stacks("sizes"), lags=measuring.TOO_EARLY)
    for lags in (measuring.LAGS, *measuring.HALVES):
        for band in (measuring.BROAD, *measuring.OCTAVES):
            add("layer", before, stacks("layer"), band, lags)
    for name in ("year", "trap", "trap_plain"):
        days = stacks(name)
        reference = measuring.stacked(days[:case.BEFORE])
        add(name, reference, days)
        # the same with 100 samples a second, for the one it matters to and, on some days, for the errors of `dtw`
        reference, days = measuring.finer(reference), [measuring.finer(d) for d in days]
        add(f"{name}_100", reference, days, methods=("stretching",))
        if name == "year":
            add(f"{name}_100", reference, days, methods=("dtw",), every=4)
    table = pd.concat(tables, ignore_index=True)
    table.to_parquet(ROOT / "data" / "measured.parquet")
    pd.DataFrame(said).to_csv(ROOT / "data" / "warnings.csv", index=False)
    print(Counter((s["case"], s["warning"]) for s in said))
    print(table.groupby(["case", "method"]).status.value_counts().unstack())


if __name__ == "__main__":
    clean()
    example()
    main()
