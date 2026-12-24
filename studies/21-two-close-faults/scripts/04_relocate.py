# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Every draw located, then relocated: two cases, two models, picks alone or with delays, two
programs. GrowClust with the bootstrap that its stated errors need in the mean model only: it takes
most of the time, and changes no place.

Writes results/relocations.parquet (not committed): one row for each event of each run; and
results/weight_zero.csv: the picks that Hypoinverse gave no weight in the first locations; and
results/warnings.csv: how many warnings of each kind seis gave.
"""

import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import relocating  # noqa: E402
import seis.io as sio  # noqa: E402
from seis.warnings import SeisWarning  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv")
given_warnings = Counter()
warnings.simplefilter("always")
warnings.showwarning = lambda message, category, *_: given_warnings.update([category.__name__] if issubclass(category, SeisWarning) else [])

out, unused, spent = [], [], {}
for number in range(1, case.DRAWS + 1):
    tables = sio.read_events(STUDY / "data" / f"picks-{number:02d}.xml")
    delays = pd.read_csv(STUDY / "data" / f"delays-{number:02d}.csv")
    for model_name in case.given_models():
        model = relocating.layered(model_name)
        located = relocating.first_locations(tables, stations, model)
        weights = located.arrivals.time_weight
        unused.append(dict(draw=number, model=model_name, picks=len(weights), weight_zero=int((weights == 0).sum())))
        measured = relocating.measured_delays(delays, located, number)
        for name, pair in case.CASES.items():
            some = relocating.some_of(located, pair, events)
            both = measured.event_id_1.isin(some.events.event_id) & measured.event_id_2.isin(some.events.event_id)
            labels = dict(case=name, model=model_name)
            out.append(relocating.start_rows(some, **labels, data="picks", program="hypoinverse"))
            for data, given in (("picks", None), ("picks and delays", measured[both])):
                for program in relocating.PROGRAMS:
                    start = time.perf_counter()
                    table = relocating.relocate(program, some, stations, model, given, relocating.N_BOOTSTRAP[model_name])
                    spent[program] = spent.get(program, 0) + time.perf_counter() - start
                    out.append(relocating.rows(table, **labels, data=data, program=program))
    print(f"draw {number}:", {k: round(v, 1) for k, v in spent.items()}, "s so far", flush=True)
pd.concat(out, ignore_index=True).to_parquet(STUDY / "results" / "relocations.parquet")
pd.DataFrame(unused).to_csv(STUDY / "results" / "weight_zero.csv", index=False)
pd.DataFrame(given_warnings.items(), columns=["warning", "times"]).to_csv(STUDY / "results" / "warnings.csv", index=False)
