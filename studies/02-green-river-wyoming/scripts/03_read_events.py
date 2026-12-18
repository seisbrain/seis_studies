# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Read the UUSS phase-data QuakeML of every event into one set of event tables."""

import pickle
import sys
import time

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import seis.io as sio
from common import DATA, OUT
from seis import core

files = sorted((DATA / "comcat" / "phase_uu").glob("*.xml"))
t0 = time.time()
tables = core.concat_tables([sio.read_events(f) for f in files])
import json

(OUT / "input.json").write_text(
    json.dumps(
        dict(
            files=len(files),
            seconds=time.time() - t0,
            events=len(tables.events),
            picks=len(tables.picks),
            arrivals=len(tables.arrivals),
            amplitudes=len(tables.amplitudes),
            magnitudes=len(tables.magnitudes),
            phases=tables.arrivals.phase.value_counts().to_dict(),
            datum=1990,
            fixed=480,
            min_picks=5,
            iterations=4,
            full_distance=250000,
            pn_threshold=0.3,
            min_cc=0.7,
            frequency=[2, 15],
            lag=0.3,
            window=[-0.2, 1],
            radius=150000,
            collapse_radius=450000,
            tstar=0.02,
            spreading="r_power_n",
            p_sigma=0.02,
            offset=0,
            grid=250,
            gaps=[180, 90],
            collapse_gap=300,
            max_distance=300000,
            min_polarities=6,
            old_commit="1363348",
        ),
        indent=2,
    )
)
print(f"read {len(files)} files in {time.time() - t0:.1f} s: {tables}")
# Attach the ComCat id (file stem) to the UUSS event id
ids = {}
for f in files:
    tb = sio.read_events(f)
    ids[tb.events.event_id.iloc[0]] = f.stem
ev = tables.events.assign(comcat_id=tables.events.event_id.map(ids))
pickle.dump(
    {"tables": tables, "comcat_id": ev.set_index("event_id").comcat_id},
    open(OUT / "tables_uu.pkl", "wb"),
)

p = tables.picks
a = tables.arrivals
print("pick phase_hint:", p.phase_hint.value_counts(dropna=False).to_dict())
print("arrival phase:", a.phase.value_counts().to_dict())
print("pick channels:", p.channel.str[:2].value_counts().to_dict())
print(
    "pick eval:",
    p.evaluation_mode.value_counts().to_dict(),
    p.evaluation_status.value_counts().to_dict(),
)
print("polarity:", p.polarity.value_counts(dropna=False).to_dict())
print("amplitude types:", tables.amplitudes.type.value_counts().to_dict())
print("magnitude types:", tables.magnitudes.magnitude_type.value_counts().to_dict())
print("networks:", p.network.value_counts().to_dict())
