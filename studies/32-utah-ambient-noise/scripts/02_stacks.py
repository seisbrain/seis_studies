# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""From the records to one stack of correlations a month, by the recipe of seis's guide "Correlate
ambient noise". Written to results/stacks/<month>.pickle (not committed) and results/windows.csv."""
import pickle
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import seis
import seis.waveform as wf

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from utah import DATA, OUT, chosen_months  # noqa: E402

# What the guide leaves to the user, for periods of 5 to 40 s:
WINDOW, OVERLAP = 4.5 * 3600, 1800  # s: the author's windows, one every 4 hours
RESPONSE_BAND = (0.002, 0.004, 0.4, 0.5)  # Hz: the author keeps 4 to 500 s
BAND = (0.015, 0.02, 0.25, 0.3)  # Hz: wider than the periods by a quarter
SMOOTH = 0.01  # Hz: half of the lowest frequency, as in the guide's example
MAX_LAG = 1000.0  # s: 582 km at 1.5 km/s, and 14 times 40 s after it

warnings.simplefilter("ignore", seis.warnings.MissingWaveformWarning)  # counted below
inventory = seis.read_inventory(DATA / "stations.xml")
(OUT / "stacks").mkdir(parents=True, exist_ok=True)
rows = []
for month in chosen_months():
    start = time.perf_counter()
    records = seis.spool(DATA / "records" / f"{month:%Y-%m}")
    windows = (
        records.chunk(time=WINDOW, overlap=OVERLAP, align=True)
        .remove_response(inventory, output="VEL", pre_filt=RESPONSE_BAND)
        .concatenate(seed_id=None)
    )
    correlations = (
        wf.reject_windows(windows, max_over_std=10)
        .detrend("time")
        .taper(time=0.05)
        .whiten(smooth_size=SMOOTH, time=BAND)
        .normalize("time", norm="bit")
        .correlate(seed_id=None, max_lag=MAX_LAG)
    )
    stack = wf.stack(correlations)[0]
    (OUT / "stacks" / f"{month:%Y-%m}.pickle").write_bytes(pickle.dumps(stack))

    there = pd.Series([i for w in windows for i in w.get_array("seed_id").tolist()]).value_counts()
    ids = stack.get_array("seed_id").tolist()
    used = stack.get_array("n_windows").diagonal()
    rows += [
        dict(month=f"{month:%Y-%m}", station=i.split("..")[0], n_possible=6 * month.days_in_month,
             n_recorded=there[i], n_used=n)
        for i, n in sorted(zip(ids, used, strict=True))
    ]
    print(f"{month:%Y-%m}: {len(ids)} stations, {len(windows)} windows, {time.perf_counter() - start:.0f} s", flush=True)
pd.DataFrame(rows).to_csv(OUT / "windows.csv", index=False)
