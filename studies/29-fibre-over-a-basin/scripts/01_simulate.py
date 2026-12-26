# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: the motion of the ground for each ground and source, by `seis.synthetic.specfem2d`.

Writes data/motion/<ground>-<source>.npz (velocity along x and up at places BETWEEN apart, in
float32) and results/simulations.csv. A run that is there already, made with the same settings, is
kept. More runs of the same ground check these:

original   one source of each ground by SPECFEM2D itself, on the same mesh with the same time steps
wider      every edge of the section 1.5 times as far away
halved     each element cut into four

It is motion, no strain: that is taken from it in 02_observe.py.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import ground  # noqa: E402
import seis.synthetic.specfem2d as sf2  # noqa: E402
from seis.test.reference.specfem2d import core as original  # noqa: E402  (writes its files and runs it)

STUDY = Path(__file__).resolve().parents[1]
MOTION = STUDY / "data" / "motion"
FREQUENCY = case.HIGHEST / 2.5  # of the Ricker pulse; the ground has its velocities there
#: The source that each ground is checked with: over basin and hill the waves cross both, and both edges.
PROOF = "blow 2075"
#: The blow has the shorter waves; the event over flat rock also tests the coarser elements below and outside.
CHECKS = [("both", PROOF, "halved"), ("flat", "event beside", "halved"),
          ("both", PROOF, "wider"), ("both", "event beside", "wider")]


def path_of(name, source, variant=""):
    return MOTION / ("-".join(filter(None, (name, source.replace(" ", "_"), variant))) + ".npz")


def places(mesh):
    """Where the motion is kept: along the fibre."""
    x = np.arange(0.0, case.CABLE["length"] + 1e-6, case.BETWEEN)
    return x, mesh.surface(x) + case.BURIED


def pushes(mesh, source):
    """The source for SPECFEM2D and for seis. (Up is positive; a blow pushes down.)"""
    blows = case.BLOWS | case.INSIDE
    if source in blows:
        x = blows[source]
        depth = float(mesh.surface(x))
        return (dict(x=x, depth=depth, force=(0.0, -1.0)),
                sf2.source(x, depth, force=[0, 0, -1.0], frequency=FREQUENCY))
    x, depth, (xx, zz, xz) = case.EVENTS[source]
    return (dict(x=x, depth=depth, moment=(xx, zz, xz)),
            sf2.source(x, depth, moment_tensor=[zz, 0, xx, 0, xz, 0], frequency=FREQUENCY))


def by_original(mesh, source, x, depth, needs, lead):
    every = (needs["steps"] - 1) // (needs["samples"] - 1)
    # the wrapper of seis's tests keeps every step: here only those of the samples
    line = "NTSTEP_BETWEEN_OUTPUT_SAMPLE = {}\n".format
    original._PARAMETERS = original._PARAMETERS.replace(line(1), line(every))
    try:
        found = original.seismograms(mesh, [source], x, depth, frequency=FREQUENCY, step=needs["time_step"],
                                     n_steps=every * needs["samples"], lead=lead, quantity="velocity", timeout=None)
    finally:
        original._PARAMETERS = original._PARAMETERS.replace(line(every), line(1))
    return found["x"], found["z"]


def simulate(name, source, variant=""):
    path = path_of(name, source, variant)
    used = mesh = ground.mesh(name, source)
    if variant == "wider":
        mesh = ground.mesh(name, source, further=1.5)
    elif variant == "halved":
        mesh = ground.halved(used)
    x, depth = places(used)
    theirs, ours = pushes(used, source)
    receivers = pd.DataFrame({"x": x, "depth": depth})
    keys = dict(duration=case.DURATION, sampling_rate=case.RATE)
    needs = sf2.requirements(mesh, ours, receivers, **keys)
    made_from = json.dumps([theirs, needs["steps"], case.RATE, FREQUENCY, x.size, case.BURIED, mesh.material.shape,
                            float(np.sum(mesh.depth**2) + np.sum(mesh.x**2)), float(mesh.materials.to_numpy().sum()),
                            float(np.sum(mesh.material * np.arange(mesh.material.size).reshape(mesh.material.shape)))])
    row = dict(ground=name, source=source, variant=variant, elements=needs["elements"], steps=needs["steps"])
    if path.exists():
        with np.load(path) as f:
            if str(f["made_from"]) == made_from:
                return row | dict(seconds=float(f["seconds"]))
    begun, lead = time.time(), (needs["samples"] - 1) / case.RATE - case.DURATION
    if variant == "original":
        along, up = by_original(mesh, theirs, x, depth, needs, lead)
    else:
        patch = sf2.simulate(mesh, ours, receivers, **keys)
        up, along = patch.data[::2], patch.data[1::2]
    seconds = time.time() - begun
    if along.shape != (len(x), needs["samples"]) or not np.isfinite(along).all():
        raise RuntimeError(f"{path.name}: {along.shape}")
    np.savez(path, x=x, depth=depth, along=along.astype(np.float32), up=up.astype(np.float32), lead=lead,
             made_from=made_from, seconds=seconds)
    return row | dict(seconds=seconds)


def main():
    os.environ.setdefault("RAYON_NUM_THREADS", "1")  # of each run, as there are many at a time
    MOTION.mkdir(parents=True, exist_ok=True)
    jobs = CHECKS + [(g, PROOF, "original") for g in ("both", "layer", "basin", "hill", "flat")]
    jobs += [(g, s, "") for s in case.INSIDE for g in ("basin", "both")]
    jobs += [(g, s, "") for s in (*case.BLOWS, *case.EVENTS) for g in ("both", "basin", "layer", "hill", "flat")]
    if len(sys.argv) > 1:  # python 01_simulate.py both "blow -75" halved
        jobs = [tuple(sys.argv[1:]) + ("",) * (4 - len(sys.argv))]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        rows = []
        for done in [pool.submit(simulate, *j) for j in jobs]:
            rows.append(done.result())
            print(rows[-1], flush=True)
    if len(sys.argv) == 1:
        pd.DataFrame(rows).drop(columns="seconds").to_csv(STUDY / "results" / "simulations.csv", index=False)


if __name__ == "__main__":
    main()
