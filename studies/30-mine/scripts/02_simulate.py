# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The waves in the section, by the original SPECFEM2D (waves.py), with the panel and without it.

times     explosions (P) and forces across the section (S) at the events of case.CHECKED, to check the
          times of rays.py. Two also with a pulse of twice the frequency, and one by seis.
sources   each part of a moment tensor (xx, zz, xz) at each place of case.SOURCES, for the picker and
          the kinds of source; and checks of one source: elements half as large, and edges further away.

Writes data/waves/<name>.npz and results/simulations.csv. A run that is there already, made with the
same settings, is kept. The settings are compared by sums, which not every change alters: empty data/waves/
after a change of case.py.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import waves  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
PARTS = {"xx": (1.0, 0.0, 0.0), "zz": (0.0, 1.0, 0.0), "xz": (0.0, 0.0, 1.0)}
#: The section for the sources: no S wave comes back from its sides or its bottom in the time that is kept.
ROOM = dict(reach=(-3000.0, 3000.0), bottom=2500.0)
#: The mesh is fine enough up to so many times the pulse's peak frequency. With 2.5 the records with the
#: panel changed by up to 3.4 % with smaller elements (a first run, not kept), those without it by 1.7 %; 2 % is allowed.
FINE = {True: 3.75, False: 2.5}  # with the panel, without it
WIDER = dict(reach=(-4500.0, 4500.0), bottom=3750.0)


def jobs():
    """name: (place, what acts, with the panel, settings of the run, settings of the mesh)"""
    out, f = {}, case.CHECK_FREQUENCY
    near = dict(receivers=waves.NEAR, rate=4000.0, frequency=f)
    for name, place in case.CHECKED.items():
        for wave, at, keys in (("P", (1.0, 1.0, 0.0), dict(duration=0.75)), ("S", 1.0, dict(duration=1.35, sh=True))):
            for panel in (True, False):
                out[f"times {name} {wave} {'panel' if panel else 'solid'}"] = (place, at, panel, near | keys, dict(highest=2.5 * f))
    keys = near | dict(duration=0.75)
    for name, panel in (("beside", True), ("away", False)):
        out[f"times {name} P {'panel' if panel else 'solid'}, twice the frequency"] = (
            case.CHECKED[name], (1.0, 1.0, 0.0), panel, keys | dict(frequency=2 * f, rate=8000.0), dict(highest=5 * f))
    out["times below P panel, by seis"] = (case.CHECKED["below"], (1.0, 1.0, 0.0), True, keys | dict(by="seis"), dict(highest=2.5 * f))
    line = dict(receivers=np.c_[case.RECEIVERS, 0 * case.RECEIVERS], rate=1000.0, frequency=case.FREQUENCY, duration=1.5)
    for name, place in case.SOURCES.items():
        for part, at in PARTS.items():
            for panel in (True, False):
                out[f"sources {name} {part} {'panel' if panel else 'solid'}"] = (
                    place, at, panel, line, ROOM | dict(highest=FINE[panel] * case.FREQUENCY))
    for panel, what in ((True, "panel"), (False, "solid")):
        fine = FINE[panel] * case.FREQUENCY
        out[f"sources below 40 zz {what}, wider"] = (case.SOURCES["below 40"], PARTS["zz"], panel, line, WIDER | dict(highest=fine))
        # (that with the panel by seis, as it is the largest run; 40_oracles.py compares the two)
        out[f"sources below 40 zz {what}, smaller elements"] = (
            case.SOURCES["below 40"], PARTS["zz"], panel, line | (dict(by="seis") if panel else {}), ROOM | dict(highest=2 * fine))
    return out


def one(name, place, at, panel, keys, room):
    path = waves.path_of(name)
    mesh = waves.mesh(panel=panel, **room)
    made_from = json.dumps([place, at, {k: v for k, v in keys.items() if k != "receivers"}, float(np.abs(keys["receivers"]).sum()),
                            mesh.material.shape, float(np.sum(mesh.x**2) + np.sum(mesh.depth**2)),
                            float(mesh.materials[["vp", "vs", "density"]].to_numpy().sum()), int((mesh.material < 0).sum())])
    if path.exists():  # (made with the same settings: kept)
        with np.load(path) as f:
            if str(f["made_from"]) == made_from:
                return dict(run=name, elements=int(f["elements"]), steps=int(f["steps"])), 0.0
    begun, keys = time.time(), dict(keys)
    receivers = keys.pop("receivers")
    motion, t, needs = waves.run(mesh, *place, at, receivers, **keys)
    motion = np.array(motion)
    if motion.shape[1:] != (len(receivers), len(t)) or not np.isfinite(motion).all():
        raise RuntimeError(f"{name}: {motion.shape}")
    np.savez(path, motion=motion.astype(np.float32), time=t, made_from=made_from, elements=needs["elements"], steps=needs["steps"])
    return dict(run=name, elements=needs["elements"], steps=needs["steps"]), time.time() - begun


if __name__ == "__main__":
    waves.WAVES.mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in jobs().items() if len(sys.argv) < 2 or k.startswith(sys.argv[1])}
    with ProcessPoolExecutor(case.WORKERS) as pool:
        first = sorted(todo, key=lambda k: -todo[k][4]["highest"])  # the longest runs begin
        running = {k: pool.submit(one, k, *todo[k]) for k in first}
        rows = []
        for k in todo:
            row, seconds = running[k].result()
            rows.append(row)
            print(f"{k}: {row['elements']} elements, {row['steps']} steps, {seconds:.0f} s", flush=True)
    if len(sys.argv) < 2:
        pd.DataFrame(rows).to_csv(STUDY / "results" / "simulations.csv", index=False)
