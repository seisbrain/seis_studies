# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Every draw located, then relocated: two cases, two models, picks alone or with delays, two
programs. The mean model once more with the settings that state errors.

Writes results/relocations.parquet (not committed): one row for each event of each run; and
results/weight_zero.csv: the picks that Hypoinverse gave no weight in the first locations.
"""

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import relocating  # noqa: E402
import seis.io as sio  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv")
warnings.simplefilter("ignore")  # what became of each event is in the tables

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
            out.append(relocating.start_rows(some, **labels, data="picks", program="hypoinverse", settings="default"))
            for data, given in (("picks", None), ("picks and delays", measured[both])):
                for program in relocating.PROGRAMS:
                    runs = {"default": {}} | ({"stating errors": relocating.STATING[program]} if model_name == "mean" else {})
                    for settings, options in runs.items():
                        start = time.perf_counter()
                        table = relocating.relocate(program, some, stations, model, given, **options)
                        spent[program, settings] = spent.get((program, settings), 0) + time.perf_counter() - start
                        out.append(relocating.rows(table, **labels, data=data, program=program, settings=settings))
    print(f"draw {number}:", {" ".join(k): round(v, 1) for k, v in spent.items()}, "s so far", flush=True)
pd.concat(out, ignore_index=True).to_parquet(STUDY / "results" / "relocations.parquet")
pd.DataFrame(unused).to_csv(STUDY / "results" / "weight_zero.csv", index=False)
