# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Runs pySATSI 0.2.6 in its own environment, as seis's oracle tests do (tests/satsi/satsi_helpers.py
of seis, from which this is taken): SEIS_PYSATSI_PYTHON names its Python."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

VERSION = "0.2.6"

#: The steps of pySATSI's main program after the mechanisms are read, without its rounding: the
#: bootstrap, the averages with their uncertainties, SHmax, and the misfits. A job with a `cell` for
#: each mechanism is one inversion of a damped field: pySATSI's (`own`), and with seis's measure of
#: the differences between neighbours and its solver run to the end (`frobenius`).
_RUN = """
import contextlib
import functools
import io
import json
import sys

import numpy as np
import pandas as pd
import pySATSI  # puts its folder on the path
from functions import bootmech, fun, stress
from functions.default_params import p_dict as defaults
from scipy import sparse

#: Decimals of pySATSI's results, which it rounds to 1 (angles) and 6.
PRECISION = 13


def job(given):
    parameters = {
        **defaults,
        "angle_precision": PRECISION,
        "vector_precision": PRECISION,
        "damp_param": 0.0,
        **json.loads(str(given["parameters"])),
    }
    parameters["friction"] = np.asarray(parameters["friction"])
    table = pd.DataFrame(
        {
            "ddir": (given["strike"] + 90) % 360,
            "dip": given["dip"],
            "rake": given["rake"],
            "fault_plane_uncertainty": 0.0,
            "fault_probability": float(parameters["fracplane"]),
            "cluster_id": 0,
        }
    )
    damp = pd.DataFrame(columns=["cluster_id1", "cluster_id2"])
    samples, _ = bootmech.compute_boot(table, damp, parameters)
    mean = bootmech.uncert(samples, parameters)
    mean = fun.calc_shmax_uncert(samples, mean, parameters)
    # without cluster_id, as it sorts by it, which reorders equal values
    given = table.drop(columns="cluster_id")
    misfit, _ = stress.slickenside(given, damp, 0.0, parameters, case="mech_misfit")
    out = {f"samples_{c}": samples[c] for c in samples if c != "cluster_id"}
    out |= {f"mean_{c}": mean[c] for c in mean if c != "cluster_id"}
    return out | {
        "misfit_angle": misfit,
        "fault_probability": table["fault_probability"],
    }


def field(given):
    parameters = {**defaults, "vector_precision": PRECISION}
    parameters["report_empty_clusters"] = True
    damping = float(json.loads(str(given["parameters"]))["damp_param"])
    planes = {name: given[name] for name in ("dip", "rake")}
    planes |= {"ddir": (given["strike"] + 90) % 360, "cluster_id": given["cell"]}
    pairs = given["pairs"]
    damp = pd.DataFrame(pairs, columns=["cluster_id1", "cluster_id2"])
    job = pd.DataFrame(planes), damp, damping, parameters
    own = stress.slickenside(*job)
    G, D, slick = stress.slickenside(*job, case="slick")
    rows = np.arange(len(pairs))
    apart = np.zeros((len(pairs), pairs.max() + 1))
    apart[rows, pairs[:, 0]], apart[rows, pairs[:, 1]] = 1, -1
    r = np.sqrt(2)  # the unknowns are xx, xy, xz, yy, yz; zz is -(xx + yy)
    size = np.diag([1, r, r, 1, r])
    size = np.vstack([size, [1, 0, 0, 1, 0]])
    D = sparse.csr_array(np.kron(apart, size))
    lsmr = sparse.linalg.lsmr
    options = {"atol": 1e-14, "btol": 1e-14, "conlim": 0, "maxiter": 100_000}
    sparse.linalg.lsmr = functools.partial(lsmr, **options)
    frobenius = stress.slickenside(*job, G=G, D=D, slick=slick)
    sparse.linalg.lsmr = lsmr
    names = ["st00", "st01", "st02", "st11", "st12", "st22"]
    return {"own": own[names], "frobenius": frobenius[names]}


folder, count = sys.argv[1], int(sys.argv[2])
for k in range(count):
    with (
        np.load(f"{folder}/in{k}.npz") as given,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        result = field(given) if "cell" in given else job(given)
    arrays = {name: np.asarray(v, dtype=float) for name, v in result.items()}
    np.savez(f"{folder}/out{k}.npz", **arrays)
"""


def run(jobs):
    """pySATSI on `jobs`, each a dict of strike, dip, rake and its parameters by its own names, and
    for a field `cell` and `pairs`. A dict of arrays for each."""
    python = os.environ.get("SEIS_PYSATSI_PYTHON")
    if not python:
        raise SystemExit(f"set SEIS_PYSATSI_PYTHON to the Python of an environment with pysatsi=={VERSION} (REPRODUCE.md)")
    ask = "import importlib.metadata as m; print(m.version('pysatsi'))"
    version = subprocess.run([python, "-I", "-c", ask], capture_output=True, text=True).stdout.strip()
    if version != VERSION:
        raise SystemExit(f"SEIS_PYSATSI_PYTHON has pySATSI {version or 'not at all'}, not {VERSION}")
    with tempfile.TemporaryDirectory(prefix="pysatsi-") as tmp:
        for k, job in enumerate(jobs):
            planes = {key: np.asarray(job[key]) for key in ("strike", "dip", "rake", "cell", "pairs") if key in job}
            np.savez(Path(tmp) / f"in{k}.npz", **planes, parameters=json.dumps({a: b for a, b in job.items() if a not in planes}))
        done = subprocess.run([python, "-I", "-c", _RUN, tmp, str(len(jobs))], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"pySATSI failed:\n{done.stderr[-3000:]}")
        out = []
        for k in range(len(jobs)):
            with np.load(Path(tmp) / f"out{k}.npz") as arrays:
                out.append({name: arrays[name] for name in arrays.files})
    return out
