# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the picks: SeisBench itself, on the same records, model and arguments.

seis.pick.seisbench.pick hands an ObsPy copy of seis's stream to SeisBench's model.classify and turns
its picks into a pick table. The oracle is SeisBench alone, as its documentation runs it: the records
read by ObsPy (obspy.read), the same PhaseNet weights from the same cache, model.classify with the
same arguments. The seis step (scripts/01_pick.py) is copied first and must reproduce
results/picks.csv.
"""

from pathlib import Path
import json
import os

import numpy as np
import obspy
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(STUDY / "data/seisbench"))
import seisbench  # noqa: E402  (reads SEISBENCH_CACHE_ROOT on import)
import seisbench.models as sbm  # noqa: E402
import torch  # noqa: E402

import seis  # noqa: E402
from seis.pick import seisbench as sb  # noqa: E402

OUT = STUDY / "results"
RECORDS = STUDY / "data/ridgecrest-ml/waveforms.mseed"
ARGS = dict(strict=False, P_threshold=0.3, S_threshold=0.3)
KEY = ["network", "station", "location", "phase_hint", "time"]

# --- seis, as scripts/01_pick.py ran it ---------------------------------------------------------
study = pd.read_csv(OUT / "picks.csv", keep_default_na=False, parse_dates=["time"])
model = sbm.PhaseNet.from_pretrained("original", version_str="2")
mine = sb.pick(model, seis.spool(RECORDS), **ARGS)
mine = mine[["network", "station", "location", "channel", "phase_hint", "time", "strength"]].reset_index(drop=True)
assert len(mine) == len(study)
for c in study.columns:
    assert (mine[c].to_numpy() == study[c].to_numpy()).all(), c

# --- the oracle: SeisBench on the records as ObsPy reads them ----------------------------------
oracle_model = sbm.PhaseNet.from_pretrained("original", version_str="2")
output = oracle_model.classify(obspy.read(RECORDS), **ARGS)
oracle = pd.DataFrame(dict(
    trace_id=[p.trace_id for p in output.picks], phase_hint=[p.phase for p in output.picks],
    time=pd.to_datetime([p.peak_time.ns for p in output.picks], unit="ns"),
    start_time=pd.to_datetime([p.start_time.ns for p in output.picks], unit="ns"),
    end_time=pd.to_datetime([p.end_time.ns for p in output.picks], unit="ns"),
    strength=[float(p.peak_value) for p in output.picks]))
codes = oracle.trace_id.str.split(".", expand=True)
oracle["network"], oracle["station"], oracle["location"] = codes[0], codes[1], codes[2]
oracle.to_csv(OUT / "oracle_picks.csv", index=False)

m = study.merge(oracle, on=KEY, how="outer", suffixes=("", "_oracle"), indicator=True)
both = m[m._merge == "both"]
strength = (both.strength - both.strength_oracle).abs()
result = dict(
    oracle=f"SeisBench {seisbench.__version__} (torch {torch.__version__}): "
           "PhaseNet.from_pretrained('original', version_str='2').classify(obspy.read(records), "
           "strict=False, P_threshold=0.3, S_threshold=0.3)",
    weights=oracle_model.weights_version,
    picks=len(study), oracle_picks=len(oracle),
    seis_only=int((m._merge == "left_only").sum()), oracle_only=int((m._merge == "right_only").sum()),
    same_station_phase_and_time=len(both),
    identical_strength=int((strength == 0).sum()),
    largest_strength_difference=float(strength.max()) if len(both) else None,
    by_station_and_phase_identical=bool(
        study.groupby(["station", "phase_hint"]).size().equals(oracle.groupby(["station", "phase_hint"]).size())),
    verdict="identical" if len(both) == len(study) == len(oracle) and (strength == 0).all() else "differs",
    torch_threads=torch.get_num_threads())
(OUT / "oracle_seisbench.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
print(json.dumps(result, indent=2, default=float))
assert np.isfinite(oracle.strength).all()
