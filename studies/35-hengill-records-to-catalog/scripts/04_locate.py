# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate the events of every way, and relocate those of case.CHAINS. Beside them the operator's own picks: put
together again by the associator ("operator's picks"), and located as the operator grouped them ("operator's events").

Writes data/measured/located/<way>.pkl: for each day the located events and, for the chains, the relocated ones."""

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
import seis  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
import seis.locate.growclust as grow  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
import seis.locate.nonlinloc as nll  # noqa: E402
import seis.waveform as wf  # noqa: E402
from case import BEST, CC_BAND, CHAINS, DAYS, MEASURED, WAYS  # noqa: E402
from seis import locate  # noqa: E402

places = records.stations()
model, cut = records.model(), records.model_from_the_stations(places)


def nonlinloc(tables):
    """The one call of NonLinLoc: it takes the model as printed."""
    return nll.locate(tables, places, model)


def picks_of(tables):
    return tables.picks[tables.picks.station.isin(places.station)].drop(columns="event_id").reset_index(drop=True)


def filtered(day, times):
    """The records around the events, in the band of the correlation."""
    return seis.Spool([p for _, cut_ in records.windows(day, times)
                       for p in seis.Spool([q.update(data=np.asarray(q.data, np.float32)) for q in cut_])
                       .detrend("time").pass_filter(time=CC_BAND)])


events = {way: pickle.loads((MEASURED / "events" / f"{way}.pkl").read_bytes()) for way in WAYS}
operator = {day: records.operator(day) for day in DAYS}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    least = pd.read_csv(records.OUT / "min_picks.csv").set_index("way").min_picks
    for way, options in (("operator's picks, defaults", {}),
                         ("operator's picks", {"max_residual": 0.5, "min_picks": int(least[BEST])})):
        events[way] = {day: octo.associate(picks_of(operator[day]), places, model, **options) for day in DAYS}
    events["operator's events"] = operator

    out = {way: {day: {"associated": e[day], "located": hypo.locate(e[day], places, cut)} for day in DAYS}
           for way, e in events.items()}
    for way in (BEST, "operator's events"):
        for day in DAYS:
            out[way][day]["nonlinloc"] = nonlinloc(events[way][day])
    for day in DAYS:  # the trap: the model as printed
        out["operator's events"][day]["model as printed"] = hypo.locate(operator[day], places, model)

    for day in DAYS:
        begun = time.time()
        times = pd.concat([records.origins(out[way][day]["located"]).time for way in CHAINS])
        waveforms = filtered(day, times)
        print(day, len(times), "origins,", len(waveforms), "records,", round(time.time() - begun), "s", flush=True)
        for way in CHAINS:
            here = out[way][day]
            measured = wf.correlation_differential_times(here["located"], waveforms)
            here["cc"] = len(measured)
            here["relocated"] = grow.relocate(here["located"], places, cut, fill_cc=0.0, differential_times=pd.concat(
                [locate.catalog_differential_times(here["located"]), measured], ignore_index=True))
            here["hypodd"] = hdd.relocate(here["located"], places, cut, differential_times=pd.concat(
                [hdd.ph2dt_differential_times(here["located"], places), measured], ignore_index=True))
            if way == BEST:
                measured.to_parquet(MEASURED / f"correlations_{day}.parquet")
            print(day, way, len(measured), "correlations,", round(time.time() - begun), "s", flush=True)

(MEASURED / "located").mkdir(parents=True, exist_ok=True)
for way, days in out.items():
    (MEASURED / "located" / f"{way}.pkl").write_bytes(pickle.dumps(days))
said = pd.Series([f"{type(w.message).__name__}: {str(w.message)[:260]}" for w in caught])
print(said.value_counts().to_string())
