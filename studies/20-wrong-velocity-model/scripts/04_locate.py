# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate every draw of the picks with both programs, each model and each setting.

Settings: `default`, as users run the programs; `advised`, what the guides say for a poor model
(locating.ADVISED); `delays`, the defaults with station delays, measured in each draw from the
picks of 40 other events (case.DELAY_EVENTS). Writes results/locations.parquet, one row for each
event, draw and run (kept with the run, not committed), and results/delays.csv.
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis.io as sio  # noqa: E402
from locating import ADVISED, locate, model_of, station_delays  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
events = pd.read_csv(STUDY / "results" / "events.csv")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
draws = range(1, case.DRAWS + 1)
picks = {use: {d: sio.read_events(STUDY / "data" / "picks" / f"{use}-{d:02d}.xml") for d in draws}
         for use in ("judged", "delays")}

results, delays = [], []
for name, (label, layers) in case.given_models().items():
    for program in ("hypoinverse", "nonlinloc"):
        if program == "hypoinverse" and layers is None:
            continue  # Hypoinverse takes models of depth only
        start = time.time()
        model = model_of(program, stations, layers)

        def run(setting, draw, **settings):
            out, _ = locate(program, picks["judged"][draw], stations, model, **settings)
            results.append(out.assign(program=program, model=name, setting=setting))

        for d in draws:
            run("default", d)
            run("advised", d, **ADVISED[program])
            if name in case.WITH_DELAYS:
                found, change = station_delays(program, picks["delays"][d], stations, model)
                delays.append(pd.DataFrame(found, columns=["station", "phase", "delay"]).assign(
                    draw=d, program=program, model=name, last_change=change))
                run("delays", d, delays=found)
        print(f"{program} {name}: {time.time() - start:.0f} s", flush=True)

table = errors(pd.concat(results, ignore_index=True), events, case.to_xy)
table = table.merge(events[["event", "group"]], on="event")
table.to_parquet(STUDY / "results" / "locations.parquet", index=False)
if delays:
    delays = pd.concat(delays).groupby(["program", "model", "station", "phase"], sort=False).agg(
        delay=("delay", "median"), spread=("delay", "std"), last_change=("last_change", "max"))
    delays.round(4).reset_index().to_csv(STUDY / "results" / "delays.csv", index=False)
