# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: Computer Programs in Seismology, run as they are (SEIS_BIN_DIR names their folder).

    seismograms(site, distances, rate, samples)   hprep96, hspec96, hpulse96: the full wavefield
    curve(site, periods, n_modes, of)             srfdis96 and srfdrr96: the site's own dispersion
"""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import case

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
AT_ONCE = 40  # distances in one run
STEP = 0.25  # m/s, of the search for the modes: with the usual 5 m/s it missed two at one period


def _model(site):
    """The site as a file of the programs (km, km/s, g/cm3)."""
    m = case.SITES[site][1]
    lines = ["MODEL.01", site, "ISOTROPIC", "KGS", "FLAT EARTH", "1-D", "CONSTANT VELOCITY",
             "LINE08", "LINE09", "LINE10", "LINE11", "H VP VS RHO QP QS ETAP ETAS FREFP FREFS"]
    f = case.REFERENCE_FREQUENCY
    for h, r in zip(np.r_[np.diff(m.depth_min), 0] / 1e3, m.itertuples()):
        lines.append(f"{h:.6f} {r.vp / 1e3:.6f} {r.vs / 1e3:.6f} {r.density / 1e3:.6f} {r.qp} {r.qs} 0 0 {f} {f}")
    return "\n".join(lines) + "\n"


def _run(folder, name, *arguments):
    done = subprocess.run([BIN / name, *arguments], cwd=folder, capture_output=True, text=True, timeout=1500)
    if done.returncode:
        raise RuntimeError(f"{name}: {done.stderr[-500:]}")
    return done.stdout


def _some(site, distances, rate, samples, length):
    with tempfile.TemporaryDirectory(prefix="cps-") as folder:
        folder = Path(folder)
        (folder / "model").write_text(_model(site))
        (folder / "places").write_text("".join(f"{r / 1e3:.6f} {1 / rate} {samples} 0 0\n" for r in distances))
        # a force on the ground and a sensor beside it on the ground
        _run(folder, "hprep96", "-M", "model", "-d", "places", "-EXF", "-HS", "0", "-HR", "0", "-XL", f"{length / 1e3}")
        _run(folder, "hspec96")
        lines = _run(folder, "hpulse96", "-V", "-i", "-IMP").splitlines()  # velocity, of an impulse
    found = []
    for i, line in enumerate(lines):
        if line.strip() == "ZVF":
            n, values, k = int(lines[i + 1].split()[-1]), [], i + 3
            while len(values) < n:
                values += [float(v) for v in lines[k].split()]
                k += 1
            found.append(values)
    out = np.array(found)
    if out.shape != (len(distances), samples):
        raise RuntimeError(f"hpulse96 gave {out.shape}")
    return out


def seismograms(site, distances, rate, samples, length):
    """The vertical velocity at each distance after a blow on the ground, a row for each.

    `length` (m) is the spacing of the repeated sources that the program sums waves with: so long
    that those of the next one arrive after the record.
    """
    parts = [distances[i:i + AT_ONCE] for i in range(0, len(distances), AT_ONCE)]
    with ThreadPoolExecutor(case.WORKERS) as pool:
        return np.concatenate(list(pool.map(lambda r: _some(site, r, rate, samples, length), parts)))


def curve(site, periods, n_modes=1, of="phase"):
    """Velocity (m/s) of each mode and period, NaN where there is none.

    srfdis96 knows no damping: each period gets the velocities that the damped ground has at its
    frequency, as hspec96 takes them.
    """
    from seis.test.reference import surface  # runs the original programs, computes nothing itself

    model = case.SITES[site][1]
    out = np.full((n_modes, len(periods)), np.nan)
    for k, period in enumerate(periods):
        faster = np.log(1 / period / case.REFERENCE_FREQUENCY) / np.pi
        m = model.assign(vp=model.vp * (1 + faster / model.qp), vs=model.vs * (1 + faster / model.qs))
        if of == "phase":
            table = surface.dispersion(m, [period], n_modes=n_modes, velocity_step=STEP)
        else:
            table = surface.sensitivity(m, [period], n_modes=n_modes, velocity_step=STEP)
            table = table[(table.velocity_type == of) & (table.depth_min == 0)]
        out[table["mode"], k] = table.velocity
    return out


def true_curves(site, n_modes=4):
    """The curves of the site on a fine grid of periods, as a table."""
    periods = np.geomspace(1 / 80, 2.0, 160)
    phase, group = curve(site, periods, n_modes), curve(site, periods, 1, "group")
    rows = [pd.DataFrame(dict(site=site, velocity_type="phase", mode=n, period=periods, velocity=c)) for n, c in enumerate(phase)]
    rows.append(pd.DataFrame(dict(site=site, velocity_type="group", mode=0, period=periods, velocity=group[0])))
    return pd.concat(rows).dropna()
