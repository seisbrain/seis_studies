# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Three of the shortest simulations once more, into a temporary folder: are they the same bit for bit as
those in data/waves/, which may have been made on another commit of seis?

    41_repeat.py COMMIT WAVES_COMMIT      the seis that is installed, and that of data/waves/

A hash is the SHA-256 of all that a file of 02_simulate.py holds: the name, type, shape and bytes of each
array. Writes results/repeated_simulations.csv.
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
import waves  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
#: P and S waves by the original SPECFEM2D, and P waves by seis's version of it.
AGAIN = ("times below P panel", "times away S solid", "times below P panel, by seis")


def hash_of(path):
    found = hashlib.sha256()
    with np.load(path) as f:
        for k in sorted(f.files):
            found.update(f"{k} {f[k].dtype} {f[k].shape} ".encode() + f[k].tobytes())
    return found.hexdigest()


def again(name, folder):
    kept = hash_of(waves.path_of(name))
    simulate = import_module("02_simulate")
    waves.WAVES = Path(folder)  # (of this process alone)
    simulate.one(name, *simulate.jobs()[name])
    return kept, hash_of(waves.path_of(name))


if __name__ == "__main__":
    commit, waves_commit = sys.argv[1:]
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(min(3, case.WORKERS), max_tasks_per_child=1) as pool:
        found = list(pool.map(again, AGAIN, [folder] * len(AGAIN)))
    table = pd.DataFrame(dict(run=AGAIN, kept_commit=waves_commit, again_commit=commit, kept_sha256=[a for a, _ in found],
                              again_sha256=[b for _, b in found], equal=[a == b for a, b in found]))
    table.to_csv(RESULTS / "repeated_simulations.csv", index=False)
    print(table.to_string())
    if not table.equal.all():
        raise SystemExit("a simulation that was made again is not the same: empty data/waves/ and run the study again")
