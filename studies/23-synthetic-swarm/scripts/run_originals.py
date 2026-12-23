# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The originals of the statistics, each in its own environment; 40_oracles.py runs this with

    python -I scripts/run_originals.py seismostats | planes | faults < given.json

SeismoStats (SEIS_SEISMOSTATS_PYTHON): completeness, b and b-positive. hypo_fault_imaging
(SEIS_FAULT_IMAGING_PYTHON): the plane at each event. FaultNVC (SEIS_FAULTNVC_PYTHON): the planes that
events lie on.
Prints the result as JSON in the last line.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import warnings

os.environ |= {"OMP_NUM_THREADS": "1", "MPLBACKEND": "agg"}
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.simplefilter("ignore")


def seismostats(cases):
    from seismostats.analysis import BPositiveBValueEstimator, ClassicBValueEstimator, estimate_mc_maxc

    out = []
    for case in cases:
        m, mc = np.array(case["magnitudes"]), case["mc"]
        b, plus = ClassicBValueEstimator(), BPositiveBValueEstimator()
        b.calculate(m, mc=mc, delta_m=0.1)
        plus.calculate(m, mc=float(m.min()), delta_m=0.1, dmc=0.1)
        out.append({"completeness": float(estimate_mc_maxc(m, fmd_bin=0.1)[0]), "b": float(b.b_value),
                    "b_uncertainty": float(b.std), "events_above": int(b.n), "b_positive": float(plus.b_value)})
    return out


def planes(given):
    sys.path.insert(0, given["source"])
    import fault_network
    import numba

    @numba.njit
    def seed():
        np.random.seed(1)

    seed()
    with tempfile.TemporaryDirectory() as folder:
        name = os.path.join(folder, "events.csv")
        pd.DataFrame(given["events"]).to_csv(name, sep=";", index=False)
        _, table, *_ = fault_network.faultnetwork3D(
            {"hypo_file": name, "hypo_sep": ";", "mag_type": "ML", "n_mc": 1000, "r_nn": given["max_separation"], "dt_nn": 1e7})
    return table[["nor_x_mean", "nor_y_mean", "nor_z_mean", "nr_fits"]].to_numpy(float).tolist()


def faults(given):
    sys.path.insert(0, given["source"])
    from fnvc import FaultHDBSCAN

    events = pd.DataFrame(given["events"])
    method = FaultHDBSCAN(max_neighbors_normal_vector=given["max_neighbors"], min_neighbors_normal_vector=given["min_events"],
                          max_dist_neighbors=1e3, min_planarity=1.25)
    method.calc_normal_vector(events, id_points=events.index.values, max_workers=1)
    labels = method.fit_predict(min_cluster_size=given["min_events"], min_samples=given["min_events"], cluster_selection_epsilon=0.0)
    found, events = method.output_planes(labels)
    events = events.reset_index().sort_values("id")
    return {"planes": found.reset_index().to_dict("list"), "cluster": events["index_cluster"].tolist()}


given = json.load(sys.stdin)
with contextlib.redirect_stdout(io.StringIO()):
    result = {"seismostats": seismostats, "planes": planes, "faults": faults}[sys.argv[1]](given)
print(json.dumps(result, default=float))
