# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Why seis's HypoDD and the original differ in depth with the picks alone in the mean model.

The first draw again, in both programs, with the model as it is and with the two layer tops that
lie at the events' depths moved 1 km away from them. Writes results/oracle_layer_tops.csv.
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import relocating  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
from seis.core import to_obspy  # noqa: E402
from seis.core._relative import event_numbers  # noqa: E402
from seis.test.reference import hypodd as ref_hdd  # noqa: E402
from seis.test.reference.hypodd.core import _read_reloc  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
AWAY = {5500.0: 4500.0, 8000.0: 9000.0}  # the events lie between 6 and 8 km
if not (Path(os.environ.get("SEIS_BIN_DIR", "")) / "hypoDD").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
warnings.simplefilter("ignore")
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv")
tops, vp, vs = case.given_models()["mean"]
models = {"as it is": relocating.layered("mean"),
          "tops 1 km away": relocating.velocity.layered_model(np.array([AWAY.get(t, t) for t in tops]), vp, vs)}
located = relocating.first_locations(sio.read_events(STUDY / "data" / "picks-01.xml"), stations, models["as it is"])

out = []
for name, pair in case.CASES.items():
    some = relocating.some_of(located, pair, events)
    times = hdd.ph2dt_differential_times(some, stations)
    objects = to_obspy(some)
    names = {number: event for event, number in event_numbers(objects).items()}
    for label, model in models.items():
        ours = hdd.relocate_tables(some, stations, model, differential_times=times).set_index("event_id").depth
        with tempfile.TemporaryDirectory() as work:
            ref_hdd.relocate(objects, stations, model, catalog_dt=times, workdir=work)
            theirs = _read_reloc(Path(work) / "hypoDD.reloc")
        apart = (ours - 1000 * theirs.set_index(theirs.number.map(names)).depth).abs()
        assert len(apart) == len(ours) and apart.notna().all()
        out.append(dict(case=name, model=label, events=len(apart), depth_median=apart.median(),
                        depth_worst_tenth=apart.quantile(0.9), depth_largest=apart.max()))
out = pd.DataFrame(out).round(1)
out.to_csv(STUDY / "results" / "oracle_layer_tops.csv", index=False)
print(out.to_string())
