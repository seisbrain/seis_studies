# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The basic traces by the original hspec96, from each place and depth to each station, and the
arrival times; both checked.

Check 1: the traces of the farthest station from a run twice as long, as too short a run wraps
around (in % of the largest value, 0.5 to 4 Hz). Check 2: in clean records P begins (reaches 30 % of its
largest motion) at the calculated time. Beyond 69 km it is some 0.1 s late, as the first wave, along
the layer 16 km deep, is weaker than the direct one behind it. A smaller share would not do: at 50
samples a second a sharp onset rings a little before it comes. That seismograms.py makes
the right records of them was checked against the exact ones of a whole space in study 22.

Writes data/basis.npz, results/arrivals.csv and results/check.json.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seismograms as sg  # noqa: E402
from arrivals import first_arrival  # noqa: E402
from seis.core import velocity  # noqa: E402
from seis.test.reference import hspec96  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
ALLOWED = 3.0  # %
LATE = 0.02, 0.15  # s: of the onsets, in the median and at most

sites = case.STATIONS[["x", "y"]].to_numpy()
distances = np.array([np.hypot(*(sites - place).T) for place in case.PLACES])  # (place, station)
model = velocity.layered_model(**case.LAYERS)


def basis(depth, distances, duration):
    """(distance, component of sg.NAMES, time), from the origin time on."""
    order = np.argsort(distances)
    out = hspec96.compute_arrays(model, source_depths=[depth], distances=distances[order], sampling_rate=case.RATE, duration=duration, timeout=7200)
    data = out["data"][0, 0][:, [out["components"].index(n) for n in sg.NAMES]]
    return data[np.argsort(order)]


kept = STUDY / "data" / "basis.npz"
if not kept.exists():  # some 7 minutes
    with ThreadPoolExecutor(3) as pool:
        traces = np.array(list(pool.map(lambda d: basis(d, distances.ravel(), case.AFTER), case.DEPTHS)))
    np.savez(kept, traces=traces.reshape(len(case.DEPTHS), *distances.shape, len(sg.NAMES), -1).swapaxes(0, 1))
traces = np.load(kept)["traces"]  # (place, depth, station, component, time)

far = np.unravel_index(distances.argmax(), distances.shape)
longer = basis(case.DEPTHS[0], distances[far][None], 2 * case.AFTER)[0][:, : traces.shape[-1]]
band = butter(4, (0.5, 4.0), "bandpass", fs=case.RATE, output="sos")
a, b = (sosfiltfilt(band, x) for x in (traces[far[0], 0, far[1]], longer))
wrap = 100 * float(np.abs(a - b).max() / np.abs(b).max())

rows, onset = [], []
times = np.arange(traces.shape[-1]) / case.RATE
for i, j, k in np.ndindex(traces.shape[:3]):
    t = {w: first_arrival(case.LAYERS["depth"], case.LAYERS["v" + w.lower()], case.DEPTHS[j], distances[i, k]) for w in "PS"}
    rows += [(i, case.DEPTHS[j], case.STATIONS.station[k], w, distances[i, k], t[w]) for w in "PS"]
    z = np.abs(sg.velocity(sg.combine(traces[i, j, k], sg.moment_tensor(30, 60, 40), 37.0), 1.0, 5.0, case.RATE)).max(0)
    largest = z[(times > t["P"] - 0.05) & (times < t["P"] + 0.4)].max()
    onset.append(times[np.argmax(z > 0.3 * largest)] - t["P"])
pd.DataFrame(rows, columns=["place", "depth", "station", "phase", "distance", "travel_time"]).round(4).to_csv(
    STUDY / "results" / "arrivals.csv", index=False)
check = dict(allowed_percent=ALLOWED, twice_as_long_percent=round(wrap, 2), allowed_onset=LATE,
             onset_median=round(float(np.median(np.abs(onset))), 3), onset_largest=round(float(np.abs(onset).max()), 3))
print(check)
(STUDY / "results" / "check.json").write_text(json.dumps(check, indent=1) + "\n")
if wrap > ALLOWED or check["onset_median"] > LATE[0] or check["onset_largest"] > LATE[1]:
    raise SystemExit("the seismograms or the arrival times are not good enough")
