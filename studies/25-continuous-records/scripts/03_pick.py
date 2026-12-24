# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of every hour and draw, picked with the four pickers.

Three more runs of the quiet hour: without any noise (draw 1, the baseline), and with half and
twice the energy of the scattered waves. Records are not kept. Writes, not committed,
results/picks.parquet and results/arrivals.parquet (the truth).
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import chains  # noqa: E402
import records  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
runs = [("quiet, clean", "quiet", 1, dict(clean=True))]
for draw in range(1, case.DRAWS + 1):
    runs += [("quiet", "quiet", draw, {}), ("busy", "busy", draw, {}),
             ("quiet, half the scattering", "quiet", draw, dict(scatter=0.5)), ("quiet, twice the scattering", "quiet", draw, dict(scatter=2.0))]

picks, truth, spent = [], [], {}
for name, kind, draw, options in runs:
    start = time.perf_counter()
    motion, events, arrivals = records.hour(kind, draw, **options)
    waves = records.stream(motion)
    spent["records"] = spent.get("records", 0) + time.perf_counter() - start
    truth.append(arrivals.assign(hour=name, draw=draw))
    for picker, run in chains.PICKERS.items():
        start = time.perf_counter()
        table = run(waves)
        spent[picker] = spent.get(picker, 0) + time.perf_counter() - start
        picks.append(table.assign(hour=name, draw=draw, picker=picker))
    print(name, draw, {k: round(v) for k, v in spent.items()}, "s so far", flush=True)
pd.concat(picks, ignore_index=True).to_parquet(RESULTS / "picks.parquet")
pd.concat(truth, ignore_index=True).to_parquet(RESULTS / "arrivals.parquet")
