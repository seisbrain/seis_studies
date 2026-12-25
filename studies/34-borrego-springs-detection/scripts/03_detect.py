# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""seis.detect with each of DETECTORS: detections at the 8 stations in the two days, on the same records reversed
in time and on a quiet day; and in the two days with the detectors of each half of the known events (not for the
last of them, to save time).

data/measured/detections/<name>.pkl: the detectors, and the detections of each run."""

import pickle
import resource
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import DETECT, DETECTORS, MEASURED, OUT, WINDOW, known, records  # noqa: E402
from seis import detect  # noqa: E402

(MEASURED / "detections").mkdir(exist_ok=True)
days, reverse, quiet, before = (records(f, DETECT) for f in ("days", "reversed", "quiet", "before"))
rows, notes = [], []
for way, (min_cc, false_alarm_rate) in DETECTORS.items():
    kept = {}
    for name, half in [("all", None)] + [("half 0", 0), ("half 1", 1)] * (way != "single 100"):
        begin = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            detectors = detect.make_detectors(known(half), days, **WINDOW, min_cc=min_cc)
            detectors = detect.set_thresholds(detectors, quiet, false_alarm_rate=false_alarm_rate)
            made = time.time() - begin
            runs = {"days": days, "reversed": reverse, "before": before} if half is None else {"days": days}
            kept[name] = {"detectors": detectors} | {k: detect.scan(r, detectors) for k, r in runs.items()}
        notes += [{"way": way, "run": name, "warning": f"{w.category.__name__}: {w.message}"[:300]} for w in caught]
        table = detectors.table.assign(way=way, run=name)
        rows.append(table)
        print(way, name, f"{made:.0f} s, scans {time.time() - begin - made:.0f} s,", len(table), "detectors,",
              {k: len(v) for k, v in kept[name].items() if k != "detectors"},
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
    (MEASURED / "detections" / f"{way}.pkl").write_bytes(pickle.dumps(kept))

t = pd.concat(rows)
t.groupby(["way", "run", "station"]).agg(
    detectors=("n_events", "size"), events=("n_events", "sum"), largest_group=("n_events", "max"),
    waveforms=("n_dimensions", "sum")).reset_index().to_csv(OUT / "detectors.csv", index=False)
notes = pd.DataFrame(notes, columns=["way", "run", "warning"])
notes.groupby(["way", "run", "warning"]).size().rename("times").reset_index().to_csv(OUT / "warnings.csv", index=False)
print(notes.warning.value_counts().to_string())
