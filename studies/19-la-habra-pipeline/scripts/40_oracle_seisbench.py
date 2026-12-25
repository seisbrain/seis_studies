# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the picks: SeisBench itself, on the same records, model and arguments.

seis.pick.model_pick hands seis's records to the classify of the SeisBench model it is given and turns
its picks into a pick table. The oracle is SeisBench alone, as its documentation runs it: the records
read by ObsPy (obspy.read), the same PhaseNet weights from the same cache, and model.classify with the
same arguments. The seis step (scripts/01_picks.py) is rerun first and must reproduce
results/picks.csv. Then the network's picks are matched to SeisBench's picks as scripts/03_compare.py
matches them to seis's.
"""

from pathlib import Path
import io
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
from seis import pick  # noqa: E402
import seis.io as sio  # noqa: E402

OUT = STUDY / "results"
RECORDS = STUDY / "data/lahabra-pipeline/waveforms.mseed"
ARGS = dict(P_threshold=0.1, S_threshold=0.1)  # as scripts/01_picks.py
KEY = ["network", "station", "location", "phase_hint", "time"]
# A pick's id (uuid4) and the wall-clock time it was made change on every run.
VOLATILE = ["resource_id", "creation_time"]

# --- seis, as scripts/01_picks.py ran it --------------------------------------------------------
study = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str},
                    parse_dates=["time", "time_min", "time_max"])
model = sbm.PhaseNet.from_pretrained("original", version_str="2", update=False)
mine = pick.model_pick(seis.spool(RECORDS), model, p_threshold=0.1, s_threshold=0.1)
fresh = pd.read_csv(io.StringIO(mine.to_csv(index=False)), keep_default_na=False, dtype=str)
saved = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype=str)
assert fresh.drop(columns=VOLATILE).equals(saved.drop(columns=VOLATILE)), "not the study's picks"

# --- the oracle: SeisBench on the records as ObsPy reads them -----------------------------------
oracle_model = sbm.PhaseNet.from_pretrained("original", version_str="2", update=False)
output = oracle_model.classify(obspy.read(RECORDS), **ARGS)
oracle = pd.DataFrame(dict(
    trace_id=[p.trace_id for p in output.picks], phase_hint=[p.phase for p in output.picks],
    time=pd.to_datetime([p.peak_time.ns for p in output.picks], unit="ns"),
    time_min=pd.to_datetime([p.start_time.ns for p in output.picks], unit="ns"),
    time_max=pd.to_datetime([p.end_time.ns for p in output.picks], unit="ns"),
    probability=[float(p.peak_value) for p in output.picks]))
codes = oracle.trace_id.str.split(".", expand=True)
oracle["network"], oracle["station"], oracle["location"] = codes[0], codes[1], codes[2]
oracle = oracle.sort_values(["time", "trace_id", "phase_hint"], kind="stable").reset_index(drop=True)
oracle[["network", "station", "location", "phase_hint", "time", "time_min", "time_max", "probability"]].to_csv(
    OUT / "oracle_picks.csv", index=False)

m = study.merge(oracle, on=KEY, how="outer", suffixes=("", "_oracle"), indicator=True)
both = m[m._merge == "both"]
probability = (both.probability - both.probability_oracle).abs()
same_window = (both.time_min == both.time_min_oracle) & (both.time_max == both.time_max_oracle)


# --- the study's pick statistics from SeisBench's picks (scripts/03_compare.py's matching) -------
def match(left, right, tolerance):
    """scripts/03_compare.py's one-to-one matching by time within `tolerance` (s)."""
    from scipy.optimize import linear_sum_assignment
    dt = (right.time.to_numpy("datetime64[ns]")[None, :]
          - left.time.to_numpy("datetime64[ns]")[:, None]) / np.timedelta64(1, "s")
    cost = np.abs(dt)
    cost[cost > tolerance] = 1.0e6
    i, j = linear_sum_assignment(cost)
    return [(left.index[a], right.index[b], dt[a, b]) for a, b in zip(i, j) if cost[a, b] <= tolerance]


def pick_stats(auto):
    ref = sio.read_events(STUDY / "data/lahabra-pipeline/scsn_events.xml")
    scsn_picks = ref.picks[ref.picks.station.isin(auto.station) & (ref.picks.network == "CI")]
    rows = []
    for (sta, phase), g in scsn_picks.groupby(["station", "phase_hint"]):
        possible = auto[(auto.station == sta) & (auto.phase_hint == phase)]
        rows.extend(dict(phase=phase, difference=d) for _, _, d in match(g, possible, 0.5))
    pairs = pd.DataFrame(rows)
    out = {}
    for phase, g in pairs.groupby("phase"):
        n = int((scsn_picks.phase_hint == phase).sum())
        out[phase] = dict(total=n, matched=len(g), automatic=int((auto.phase_hint == phase).sum()),
                          recall=len(g) / n, median_abs=float(g.difference.abs().median()))
    return out


metrics = json.loads((OUT / "metrics.json").read_text())
oracle_stats = pick_stats(oracle)
seis_stats = {k: metrics[k] for k in ("P", "S")}
assert pick_stats(study) == seis_stats  # the copy of 03_compare.py's matching gives the study's numbers
identical = (len(both) == len(study) == len(oracle) and bool((probability == 0).all()) and bool(same_window.all()))
result = dict(
    oracle=f"SeisBench {seisbench.__version__} (torch {torch.__version__}): "
           "PhaseNet.from_pretrained('original', version_str='2', update=False).classify(obspy.read(records), "
           "P_threshold=0.1, S_threshold=0.1)",
    weights=oracle_model.weights_version,
    picks=len(study), oracle_picks=len(oracle),
    seis_only=int((m._merge == "left_only").sum()), oracle_only=int((m._merge == "right_only").sum()),
    same_station_phase_and_time=len(both),
    same_window=int(same_window.sum()),
    identical_probability=int((probability == 0).sum()),
    largest_probability_difference=float(probability.max()) if len(both) else None,
    pick_statistics=dict(seis=seis_stats, oracle=oracle_stats, same=oracle_stats == seis_stats),
    tolerance="none: seis passes SeisBench's picks on unchanged, so every pick must be the same",
    verdict="identical" if identical else "differs: not explained",
    torch_threads=torch.get_num_threads())
(OUT / "oracle_seisbench.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
print(json.dumps(result, indent=2, default=float))
assert np.isfinite(oracle.probability).all()
