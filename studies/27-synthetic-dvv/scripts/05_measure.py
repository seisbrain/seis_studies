# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""dv/v of every day and pair with the four methods. Writes data/measured.parquet.

Beside it results/layer_clean.csv: which part of the change of the top layer they see without any
noise, for a small change and for the one of the study. And results/example_wcc.csv: what `wcc`
says of a change beyond its `max_dvv`, in the example waveforms of seis. And results/warnings.csv:
all that seis warned of.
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
        rows.append(t.groupby(["change", "method"], sort=False).part.mean().reset_index().assign(frequency_min=band[0], frequency_max=band[1]))
    table = pd.concat(rows).pivot(index=["frequency_min", "frequency_max", "change"], columns="method", values="part").reset_index()
    table.round(4).to_csv(ROOT / "results" / "layer_clean.csv", index=False)
    print(table.round(3).to_string(index=False))


def example():
    rows = []
    for change in (0.0, 0.004, 0.02):
        reference, current = examples.make_dvv_pair(dvv=np.full(20, change), noise_level=0.4)
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            t = dvv.wcc(reference, current, lag_min=10, lag_max=60, window_length=10, max_dvv=0.006)
        rows.append(dict(change=100 * change, waveforms=len(t), median=100 * t.dvv.median(), largest=100 * t.dvv.abs().max(),
                         stated=100 * t.dvv_uncertainty.median(), cc=t.cc.median(), status=t.status.max(), warnings=len(given)))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(ROOT / "results" / "example_wcc.csv", index=False)
    print(table.to_string(index=False))


def main():
    before = measuring.stacked(stacks("before"))
    tables, said = [], []

    def add(name, reference, days, band=measuring.BROAD, lags=measuring.LAGS, methods=measuring.METHODS, every=1):
        """`every`: how many days there are from one of `days` to the next."""
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            t = measuring.measured(reference, days, band, lags, methods)
            t["patch"] *= every
        where = dict(case=name, frequency_min=band[0], frequency_max=band[1], lag_from=lags[0], lag_to=lags[1])
        said.extend(where | dict(warning=w.category.__name__, text=str(w.message)) for w in given)
        tables.append(t.assign(**where))

    add("sizes", before, stacks("sizes"))
    add("sizes", before, stacks("sizes"), lags=measuring.TOO_EARLY)
    for lags in (measuring.LAGS, *measuring.HALVES):
        for band in (measuring.BROAD, *measuring.OCTAVES):
            add("layer", before, stacks("layer"), band, lags)
    for name in ("year", "trap", "trap_plain"):
        days = stacks(name)
        add(name, measuring.stacked(days[:case.BEFORE]), days)
    # the stated error of `dtw` with 100 samples a second, on every fourth day
    days = stacks("year")
    add("year_100", measuring.finer(measuring.stacked(days[:case.BEFORE])), [measuring.finer(d) for d in days[::4]], methods=("dtw",), every=4)
    table = pd.concat(tables, ignore_index=True)
    table.to_parquet(ROOT / "data" / "measured.parquet")
    columns = ["case", "frequency_min", "frequency_max", "lag_from", "lag_to", "warning", "text"]
    pd.DataFrame(said, columns=columns).to_csv(ROOT / "results" / "warnings.csv", index=False)
    print(Counter((s["case"], s["warning"]) for s in said))
    print(table.groupby(["case", "method"]).status.value_counts().unstack())


if __name__ == "__main__":
    clean()
    example()
    main()
