# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Two of the shortest simulations once more, into a temporary folder: are they the same bit for bit as
those in data/motion/, which may have been made on another commit of seis (REPRODUCE.md)?

A hash is the SHA-256 of all that a file of 01_simulate.py holds but the time it took: the name, type,
shape and bytes of each array. Writes results/repeated_simulations.csv.
"""

import hashlib
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

simulate = import_module("01_simulate")
RESULTS = Path(__file__).resolve().parents[1] / "results"
#: One by the original SPECFEM2D and one by seis's version of it.
AGAIN = [("flat", simulate.PROOF, "original"), ("hill", simulate.PROOF, "")]


def hash_of(path):
    found = hashlib.sha256()
    with np.load(path) as f:
        for k in sorted(set(f.files) - {"seconds"}):
            found.update(f"{k} {f[k].dtype} {f[k].shape} ".encode() + f[k].tobytes())
    return found.hexdigest()


def again(name, source, variant, folder):
    kept = hash_of(simulate.path_of(name, source, variant))
    simulate.MOTION = Path(folder)  # (of this process alone)
    simulate.simulate(name, source, variant)
    return kept, hash_of(simulate.path_of(name, source, variant))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(min(len(AGAIN), case.WORKERS), max_tasks_per_child=1) as pool:
        found = list(pool.map(again, *zip(*AGAIN), [folder] * len(AGAIN)))
    table = pd.DataFrame(AGAIN, columns=["ground", "source", "variant"])
    table = table.assign(kept_sha256=[a for a, _ in found], again_sha256=[b for _, b in found], equal=[a == b for a, b in found])
    table.to_csv(RESULTS / "repeated_simulations.csv", index=False)
    print(table.to_string())
    if not table.equal.all():
        raise SystemExit("a simulation that was made again is not the same: empty data/motion/ and run the study again")
