# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Checks with plain least squares in NumPy, at the paper's depth: is seis's answer the least-squares one, what do
the paper's filter and the weakest elements change, and are these the paper's records? And two faults of
seis."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records  # noqa: E402
from case import BAND, DEPTHS, ELEMENTS, EVENTS, MODEL, OUT, RATE, WINDOW, matrix  # noqa: E402
from invert import FLAT, angle, catalog, distances, elements, green, shape, tensors  # noqa: E402
from others import CRACK, PEAKS, TENSORS  # noqa: E402
from plain import filtered, least_squares, n  # noqa: E402
from seis import greens  # noqa: E402

FREE = {"all six": np.eye(6), "Mxz = Myz = 0": np.eye(6)[[0, 1, 2, 5]],
        "no volume change": np.array([[-1, 1, 0, 0, 0, 0], [-1, 0, 1, 0, 0, 0], *np.eye(6)[3:]])}

rows, peaks, held = [], [], []
for event_id, event in EVENTS.iterrows():
    stations, velocity, after = records.load(event_id)
    away, azimuth, _ = distances(event_id, stations)
    at = np.searchsorted(after, 0.0)  # the sample at the origin time
    functions = elements(event_id, stations, event.depth, before=n)
    # seis's run, then one change at a time: the filter, fewer free elements, a shorter window
    for kind, name, window in (
            ("seis", "all six", WINDOW), ("paper", "all six", WINDOW), ("seis", "Mxz = Myz = 0", WINDOW),
            ("seis", "no volume change", WINDOW), ("seis", "all six", 230.0)):
        part = slice(round(window * RATE))
        data, g = filtered(velocity, kind, at)[..., part], filtered(functions, kind, n)[..., part]
        fit, shift, m = least_squares(data, g, FREE[name])
        rows.append({"event_id": event_id, "filter": kind, "free": name, "window": window, "fit": fit, "shift": shift,
                     **dict(zip(ELEMENTS, m, strict=True)), **shape(m), "angle_to_paper": angle(m, TENSORS[event_id])})
    # The largest displacement of each station, on the axes along and across the way from the event
    data = 1e7 * filtered(velocity, "paper", at)
    a = np.radians(azimuth)[:, None]
    turned = np.stack([data[:, 0], data[:, 1] * np.cos(a) + data[:, 2] * np.sin(a),
                       data[:, 2] * np.cos(a) - data[:, 1] * np.sin(a)], axis=1)
    codes = stations["network"] + "." + stations["station"]
    paper = PEAKS[PEAKS["event_id"] == event_id].set_index("station")["peak"].loc[codes].to_numpy()
    peaks.append(pd.DataFrame({"event_id": event_id, "station": codes, "distance": away, "azimuth": azimuth,
                               "ratio": np.abs(turned).max((1, 2)) / paper}))
    # How strongly the stations feel each part of a tensor of one size
    if event_id == "collapse":
        for depth in (600.0, 1000.0, 2000.0, 5000.0, 9000.0):
            g = filtered(elements(event_id, stations, depth, before=n), "paper", n)
            unit = np.diag([1, 1, 1, *[np.sqrt(0.5)] * 3])  # tensors of one size
            waves = np.einsum("ke,scet->ksct", unit, g).reshape(6, -1)
            values, parts = np.linalg.eigh(waves @ waves.T)
            closing = np.linalg.solve(unit, CRACK / np.linalg.norm(matrix(CRACK)))
            size = {"crack": closing, "Mxz": np.eye(6)[3], "Myz": np.eye(6)[4], "Mxy": np.eye(6)[5]}
            held.append({"depth": depth, "weakest_over_strongest": np.sqrt(values[0] / values[-1]),
                         "weakest_is_crack": abs(parts[:, 0] @ closing),
                         **{k: np.linalg.norm(v @ waves) / np.sqrt(values[-1]) for k, v in size.items()}})

# Two faults of seis. The displacement of the Green's functions isn't 0 where the traces begin. The largest first value
# of any station and element, in % of the trace's largest one and of the largest trace of its station, and how
# many warnings the Green's functions of the farthest station come with
event = EVENTS.loc["collapse"]
stations, velocity, after = records.load("collapse")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    greens.compute_for_pairs(
        MODEL, distances=distances("collapse", stations)[0].max(keepdims=True)[None], source_depths=np.array(DEPTHS)[None],
        max_frequency=BAND["freqmax"], sampling_rate=RATE, duration=WINDOW + 20.0, components=greens.MOMENT_COMPONENTS)
begins = []
for depth in DEPTHS:
    x = greens.basis_seismograms(
        green("collapse", stations), (event.latitude, event.longitude, depth), stations, quantity="displacement",
        elements=["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"], **FLAT).data
    first, most = 100 * np.abs(x[..., 0]), np.abs(x).max(axis=-1)
    begins.append({"depth": depth, "first_value": (first / most).max(),
                   "of_station": (first / most.max(axis=(1, 2), keepdims=True)).max(), "warnings": len(caught)})
# And the mode "double_couple" on a clean crack at 1 km gives a tensor that is none
crack = np.einsum("scet,e->sct", elements("collapse", stations, 1000.0, before=n), CRACK)
crack = records.spool(stations, crack, event.time - pd.Timedelta(seconds=WINDOW))
refused = tensors(catalog("collapse"), stations, crack, green("collapse", stations), mode="double_couple", errors=True)
refused = refused[["depth", "double_couple", "fit"]].assign(warnings="; ".join(refused.attrs["warnings"]))

pd.DataFrame(begins).to_csv(OUT / "first_values.csv", index=False)
refused.to_csv(OUT / "double_couple_mode.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "least_squares.csv", index=False)
pd.concat(peaks).to_csv(OUT / "peaks.csv", index=False)
pd.DataFrame(held).to_csv(OUT / "held.csv", index=False)
