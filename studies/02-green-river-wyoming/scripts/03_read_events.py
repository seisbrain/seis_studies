# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Read the UUSS phase-data QuakeML of every event into one set of event tables."""

import pickle
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import pandas as pd
import seis.io as aio
from common import DATA, OUT
from seis import core

files = sorted((DATA / "comcat" / "phase_uu").glob("*.xml"))
t0 = time.time()
tables = core.concat_tables([aio.read_events(f) for f in files])
print(f"read {len(files)} files in {time.time() - t0:.1f} s: {tables}")
# Attach the ComCat id (file stem) to the UUSS event id
ids = {}
for f in files:
    tb = aio.read_events(f)
    ids[tb.events.event_id.iloc[0]] = f.stem
ev = tables.events.assign(comcat_id=tables.events.event_id.map(ids))
pickle.dump({"tables": tables, "comcat_id": ev.set_index("event_id").comcat_id}, open(OUT / "tables_uu.pkl", "wb"))

p = tables.picks
a = tables.arrivals
print("pick phase_hint:", p.phase_hint.value_counts(dropna=False).to_dict())
print("arrival phase:", a.phase.value_counts().to_dict())
print("pick channels:", p.channel.str[:2].value_counts().to_dict())
print("pick eval:", p.evaluation_mode.value_counts().to_dict(), p.evaluation_status.value_counts().to_dict())
print("polarity:", p.polarity.value_counts(dropna=False).to_dict())
print("amplitude types:", tables.amplitudes.type.value_counts().to_dict())
print("magnitude types:", tables.magnitudes.magnitude_type.value_counts().to_dict())
print("networks:", p.network.value_counts().to_dict())
