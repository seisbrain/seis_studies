# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the detections: EQcorrscan's subspace detector with the waveforms and the thresholds of seis's
detectors, those of groups and those of single events (the defaults), on one hour of the filtered records of the two
nearest stations.

Writes results/oracle_detection.json."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import events as e  # noqa: E402
from case import DETECT, OUT, RATE, records  # noqa: E402

HOUR = pd.Timestamp("2016-06-10T10:00"), pd.Timestamp("2016-06-10T11:00")
SAMPLE = 1 / RATE
TOLERANCE = 1e-3  # of the statistic, a share of the energy (0 to 1), as in study 23; EQcorrscan has single precision


def eqcorrscan(given):
    with tempfile.TemporaryDirectory() as folder:
        np.savez(f"{folder}/given.npz", **given)
        run = subprocess.run([os.environ["SEIS_EQCORRSCAN_PYTHON"], "-I", str(Path(__file__).with_name("run_eqcorrscan.py")),
                              f"{folder}/given.npz", f"{folder}/out.npz"], text=True, capture_output=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        if run.returncode:
            raise RuntimeError(run.stderr[-3000:])
        return np.load(f"{folder}/out.npz")["rows"]


def compare(detectors, ours, station):
    """The detections of seis at a station beside those of EQcorrscan with the same detectors."""
    code = station.split(".")[1]
    piece = sorted(records("days", [station]).select(time=HOUR), key=lambda p: str(p.get_array("channel")[0]))
    start, data = pd.Timestamp(piece[0].get_coord("time").min()), [np.asarray(p.data)[0] for p in piece]
    n = min(map(len, data))
    given = {"rate": RATE, "apart": 2.0, "record0": np.array([d[:n] for d in data], np.float32)}
    names = [str(p.get_array("channel")[0])[-1] for p in piece]
    table = detectors.table[detectors.table.station == code]
    for d in table.itertuples():
        order = [list(d.components).index(c) for c in names]
        given |= {f"basis{d.Index}": detectors.bases[d.Index][:, order].astype(np.float32), f"threshold{d.Index}": d.threshold}
    theirs = pd.DataFrame(eqcorrscan(given), columns=["record", "detector", "sample", "statistic"]).astype({"detector": int})
    theirs["time"] = (start + pd.to_timedelta(theirs["sample"] * SAMPLE + detectors.pre, "s")).astype("datetime64[ns]")
    edge = pd.Timedelta("10s")
    mine = ours[(ours.station == code) & (ours.time > HOUR[0] + edge) & (ours.time < HOUR[1] - edge)].sort_values("time")
    near = pd.merge_asof(mine, theirs.sort_values("time")[["time", "detector", "statistic"]].assign(there=lambda t: t.time),
                         on="time", by="detector", direction="nearest", tolerance=pd.Timedelta("30ms"), suffixes=("", "_there"))
    same = near.there.notna()
    # seis takes what a detection explains out of the record (a window of 9 s) before it judges the next one.
    other = np.fmin(near.time.diff().dt.total_seconds(), -near.time.diff(-1).dt.total_seconds())
    first = near.assign(alone=other > 9)
    apart = (near.statistic - near.statistic_there).abs()
    all_ = mine.time.to_numpy()
    t = theirs[(theirs.time > HOUR[0] + edge) & (theirs.time < HOUR[1] - edge)].time.to_numpy()
    i = np.clip(np.searchsorted(all_, t), 1, len(all_) - 1)
    away = np.minimum(np.abs(all_[i] - t), np.abs(all_[i - 1] - t)) / np.timedelta64(1, "s")
    return {
        "detectors": len(table), "waveforms": int(table.n_dimensions.sum()),
        "detections_of_seis": len(mine), "of_these_by_EQcorrscan_at_the_same_sample": int((near.time - near.there).abs().lt(pd.Timedelta("10ms")).sum()),
        "alone_for_9_s": int(first.alone.sum()), "alone_and_the_same_sample": int((first.alone & same).sum()),
        "tolerance_of_the_statistic": TOLERANCE, "within_it": int((apart <= TOLERANCE).sum()),
        "alone_and_within_it": int((first.alone & (apart <= TOLERANCE)).sum()),
        "largest_difference_of_the_statistic_alone": float(apart[first.alone & same].max()),
        "largest_difference_of_the_statistic": float(apart[same].max()),
        "detections_of_EQcorrscan": len(t), "within_9_s_of_one_of_seis": int((away <= 9).sum()), "farther": int((away > 9).sum())}


out = {}
for way in ("groups", "single"):
    kept = e.load(way)["all"]
    out[way] = {station: compare(kept["detectors"], kept["days"], station) for station in DETECT[:2]}
    print(way, json.dumps(out[way], indent=1), flush=True)
(OUT / "oracle_detection.json").write_text(json.dumps(out, indent=1) + "\n")
