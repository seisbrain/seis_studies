# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The original ISOLA (isola_nocova) on the same records and the same seismograms of the elements, against seis."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import seis.source.isola as isola

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
from case import BAND, DATA, DEPTHS, ELEMENTS, EVENTS, OUT, RATE, WINDOW, matrix  # noqa: E402
from invert import catalog, distances, elements, green, tensors  # noqa: E402
from plain import filtered, least_squares  # noqa: E402
from seis.greens._synth import basis_arrays  # noqa: E402
from seis.test.reference import isola as original  # noqa: E402

# Share of M0; points of %; s; m. seis's own tests allow 1e-4 of M0 for the original's single precision; at 0.6 km,
# where the elements are hard to tell apart, that precision counts more (`of_single_precision`)
TOLERANCES = {"tensor": 1e-4, "tensor_at_600_m": 2e-4, "fit": 0.01, "shift": 0.0, "depth": 0.0}
SEARCH = 10.0  # s, either way

n = round(WINDOW * RATE)
rows = []
for event_id, event in EVENTS.iterrows():
    stations, velocity, after = records.load(event_id)
    at = np.searchsorted(after, 0.0)
    spool = records.spool(stations, velocity, event.time + pd.Timedelta(seconds=after[0]))
    store = green(event_id, stations)
    # seis takes the median of the window before the origin time away; the original is given it taken away
    data = velocity[..., at : at + n] - np.median(velocity[..., at - n : at], axis=-1, keepdims=True)
    order = [1, 2, 0]  # north, east, up
    away, azimuth, back = distances(event_id, stations)
    given = {
        # what seis's ISOLA itself works with: 0 before a trace begins, where the displacement isn't quite 0
        "as in seis": [basis_arrays(
            store, source_depth=depth, receiver_depth=0.0, distance=away, azimuth=azimuth,
            back_azimuth=back, quantity="velocity", sampling_rate=RATE,
            highest=BAND["freqmax"], start=np.zeros(len(stations)), npts=n,
            elements=["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"])["data"] for depth in DEPTHS],
        "without the step": [elements(event_id, stations, depth) for depth in DEPTHS]}
    steps = round(SEARCH * RATE)
    for mode in ("full", "deviatoric"):
        here = {name: tensors(catalog(event_id), stations, spool, store, mode=mode, run=run).iloc[0]
                for name, run in {"default": isola.moment_tensors, "legacy": isola.legacy.moment_tensors}.items()}
        for functions, values in given.items():
            with tempfile.TemporaryDirectory(dir=DATA / "derived") as own:  # the program writes where it runs
                out = original.invert(
                    data[:, order], np.stack(values)[:, :, order], dt=1 / RATE, **BAND, mode=mode, shift_first=-steps,
                    shift_step=1, shift_last=steps, workdir=own)
            found, fit = out["inv3"].iloc[0], 100 * out["corr"]["correlation"].max() ** 2
            there = found[ELEMENTS].to_numpy(float)
            moment = np.linalg.norm(matrix(there)) / np.sqrt(2)
            # what single precision in the filter alone does to a least-squares tensor there, in NumPy
            g = 1e20 * values[int(found["point"]) - 1]
            single, double = (
                least_squares(filtered(data, "seis", precision=p), filtered(g, "seis", precision=p),
                              np.eye(6), [int(found["shift"])])[2] * 1e20 for p in (np.float32, np.float64))
            for name, row in here.items():
                apart = np.abs(row[ELEMENTS].to_numpy(float) - there) / moment
                rows.append({
                    "event_id": event_id, "mode": mode, "seis": name, "functions": functions,
                    "depth": DEPTHS[int(found["point"]) - 1], "shift": found["shift"] / RATE, "fit": fit,
                    "tensor_difference": apart.max(), "largest_in": ELEMENTS[int(apart.argmax())],
                    "of_single_precision": np.abs(single - double).max() / moment if mode == "full" else np.nan,
                    "fit_difference": row["fit"] - fit,
                    "depth_difference": row["depth"] - DEPTHS[int(found["point"]) - 1],
                    "shift_difference": row["shift"] - found["shift"] / RATE})
pd.DataFrame(rows).to_csv(OUT / "oracle_isola.csv", index=False)
(OUT / "oracle_tolerances.json").write_text(json.dumps(TOLERANCES, indent=2) + "\n")
print(pd.DataFrame(rows).to_string())
