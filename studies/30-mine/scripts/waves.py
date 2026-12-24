# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Waves in the section through the middle of the panel, by the original SPECFEM2D.

    onset(size, t, frequency)                 when a record without noise begins
    load(name)                                motion and times of a run of 02_simulate.py
    mesh(highest, panel, reach, bottom)       the ground of case.py as elements, with the panel or without
    run(mesh, source, x, depth, ...)          the motion at receivers, by SPECFEM2D, or by seis's version of it

The section runs along x at y = 0; the panel goes on for ever across it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import case
import seis.simulate.specfem2d as sf2
from seis.core import velocity
from seis.test.reference.specfem2d import core as original  # (writes its files and runs it)

WAVES = Path(__file__).resolve().parents[1] / "data" / "waves"
#: Where the times of rays.py are checked: at the surface, and in the seam, above it and below it.
NEAR = np.array([(x, 0.0) for x in np.arange(-1200.0, 1201.0, 100.0)] + [(293.0, 503.0), (-283.0, 433.0), (113.0, 603.0)])


ONSET, FAINT = 0.02, 0.002  # of the first swing; and of the largest motion: weaker is not a wave


def onset(size, t, frequency):
    """The time at which a record without noise begins: it passes ONSET of its first swing."""
    first = np.argmax(size > FAINT * size.max())
    swing = size[first:first + int(1 / frequency / (t[1] - t[0]))].max()
    return t[np.argmax(size > ONSET * swing)]


def path_of(name):
    return WAVES / (name.replace(", ", "-").replace(" ", "_") + ".npz")


def load(name):
    """Motion (components, receivers, samples) and times (s) of a run."""
    with np.load(path_of(name)) as f:
        return f["motion"], f["time"]


def mesh(highest, panel=True, reach=(-1300.0, 1300.0), bottom=800.0):
    """The elements, fine enough up to `highest` (Hz).

    The seam is cut into layers of the same rock at the roof and the floor of the panel, or all of
    it would get elements as thin as the panel. They are the same with and without the panel.
    """
    t = case.LAYERS
    p = case.PANEL
    seam = t[t.depth < p["roof"]].iloc[-1]
    rows = pd.concat([t, pd.DataFrame([seam, seam]).assign(depth=[p["roof"], p["floor"]])]).sort_values("depth")
    model = velocity.layered_model(rows.depth, rows.vp, rows.vs, density=rows.density)
    x, roof, floor = p["half_x"], p["roof"], p["floor"]
    empty = [sf2.body([-x, x, x, -x], [roof, roof, floor, floor])] if panel else []
    return sf2.mesh(sf2.section(model, x=reach, max_depth=bottom, bodies=empty), max_frequency=highest)


def run(m, x, depth, at, receivers, *, frequency, duration, rate, sh=False, by="original"):
    """Velocity (m/s) at `receivers` (x, depth) of a source at x, depth: (receivers, samples) along x and
    up, or across the section for SH waves; and the time of each sample (s, 0 at the pulse's peak).

    `at` is what acts: a moment tensor (xx, zz, xz) or, for SH waves, a force across the section.
    The pulse is a Ricker wavelet whose spectrum peaks at `frequency`; the mesh has to be fine enough
    up to 2.5 times that.
    """
    if sh:
        ours = sf2.source(x, depth, force=[0, at, 0], frequency=frequency)
        theirs = dict(x=x, depth=depth, force=at)
    else:
        xx, zz, xz = at
        ours = sf2.source(x, depth, moment_tensor=[zz, 0, xx, 0, xz, 0], frequency=frequency)
        theirs = dict(x=x, depth=depth, moment=at)
    waves = dict(waves="SH") if sh else {}
    table = pd.DataFrame(dict(x=receivers[:, 0], depth=receivers[:, 1]))
    keys = dict(duration=duration, sampling_rate=rate, **waves)
    needs = sf2.requirements(m, ours, table, **keys)
    samples = needs["samples"]
    lead = (samples - 1) / rate - duration
    time = np.arange(samples) / rate - lead
    if by == "seis":
        data = sf2.simulate(m, ours, table, **keys).data
        return ((data,) if sh else (data[1::2], data[::2])), time, needs
    every = (needs["steps"] - 1) // (samples - 1)
    # the wrapper of seis's tests keeps every step: here only those of the samples
    line = "NTSTEP_BETWEEN_OUTPUT_SAMPLE = {}\n".format
    original._PARAMETERS = original._PARAMETERS.replace(line(1), line(every))
    try:
        found = original.seismograms(m, [theirs], *receivers.T, frequency=frequency, step=needs["time_step"],
                                     n_steps=every * samples, lead=lead, quantity="velocity", timeout=None, **waves)
    finally:
        original._PARAMETERS = original._PARAMETERS.replace(line(every), line(1))
    return ((found["y"],) if sh else (found["x"], found["z"])), time, needs
