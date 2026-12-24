# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate every draw of the picks: with the panel in the ground and without it, by both programs, with
each model and each network, and with station delays.

plain       the settings of locating.py: each model with the stations at the surface, and for NonLinLoc
            also with those underground
delays      the same with station delays, measured in each draw on the ten other events of the group
defaults    no option set, with the true layers
Besides, with the true layers: Hypoinverse with the stations underground, which it puts at one height
with the others; and the events below the panel with three stations over it. Writes
data/locations.parquet, one row for each event, draw and run.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
from locating import PROGRAMS, locate, model_of, station_delays, tables_of  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RUNS = [("surface", p, m, "plain") for p in PROGRAMS for m in case.MODELS]
RUNS += [("all", "nonlinloc", m, "plain") for m in case.MODELS] + [("surface", p, "true", "defaults") for p in PROGRAMS]
RUNS += [("three over", p, "true", "plain") for p in PROGRAMS] + [("all", "hypoinverse", "true", "plain")]
WITH_DELAYS = {("surface", "hypoinverse"), ("surface", "nonlinloc"), ("all", "nonlinloc")}


def work(network, program, name, setting):
    """All draws of one network, program and model."""
    begun = time.time()
    events = pd.read_csv(STUDY / "results" / "events.csv")
    groups = events.set_index("event").group
    stations, defaults = case.station_table(network), setting == "defaults"
    model = model_of(program, stations, case.MODELS[name][1], defaults)
    picks = pd.read_parquet(STUDY / "data" / "picks.parquet")
    picks = picks[picks.station.isin(stations.station)]
    if network == "three over":
        picks = picks[picks.group == "below"]
    out = []
    for (truth, draw), p in picks.groupby(["truth", "draw"], sort=False):
        judged = p[p.use == "judged"]
        found, _ = locate(program, tables_of(judged), stations, model, defaults=defaults)
        out.append(found.assign(truth=truth, draw=draw, setting=setting))
        if truth == "solid" or defaults or (network, program) not in WITH_DELAYS:
            continue
        for group, others in p[p.use == "delays"].groupby("group", sort=False):
            delays, change = station_delays(program, tables_of(others), stations, model)
            found, _ = locate(program, tables_of(judged[judged.group == group]), stations, model, delays=delays)
            out.append(found.assign(truth=truth, draw=draw, setting="delays", last_change=change))
    table = errors(pd.concat(out, ignore_index=True), events, case.to_xy)
    table = table.assign(network=network, program=program, model=name, group=table.event.map(groups))
    return table, f"{program}, {network}, {name}, {setting}: {time.time() - begun:.0f} s"


if __name__ == "__main__":
    with ProcessPoolExecutor(min(3, case.WORKERS)) as pool:
        tables = []
        for done in [pool.submit(work, *j) for j in RUNS]:
            table, said = done.result()
            tables.append(table)
            print(said, flush=True)
    pd.concat(tables, ignore_index=True).to_parquet(STUDY / "data" / "locations.parquet", index=False)
