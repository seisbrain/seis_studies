# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Ground velocity of an event at the stations, by the original QSEIS (not by seis).

One run of QSEIS for each event, with its own depth and distances, so that nothing is interpolated
between neighbouring events, whose records detection and correlation compare.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

import case

SAMPLES = 1024
REDUCTION = 6500.0  # m/s: a trace starts at distance / REDUCTION after the origin time
PULSE = 2.0  # samples: QSEIS's impulse, sin^2, whose spectrum is divided out again
SAMPLING = 5.0  # of the wavenumbers
FILES = {"ex": "zr", "ss": "zrt", "ds": "zrt", "cl": "zr"}


def qseis(depth, distances, model=case.TRUE_MODEL, surface=True, sampling=SAMPLING):
    """Displacement (m) for impulses of 1 N m of moment rate: {source: (distance, component, time)},
    for QSEIS's sources ex (M11=M22=M33), ss (M12), ds (M13) and cl (M33=-2 M11=-2 M22), with the
    components down, outward and clockwise."""
    order = np.argsort(distances)
    km = " ".join(f"{d / 1000:.6f}" for d in np.asarray(distances)[order])
    nodes = []
    for i, r in enumerate(model.itertuples()):  # constant layers: two nodes at each top
        values = f"{r.vp / 1000} {r.vs / 1000} {r.density / 1000} {r.qp} {r.qs}"
        if i:
            nodes.append(f"{r.depth_min / 1000} {before}")
        nodes.append(f"{r.depth_min / 1000} {values}")
        before = values
    text = "\n".join([
        f"{depth / 1000:.6f}", "0.0", "0 1", str(len(order)), km,
        f"0.0 {(SAMPLES - 1) / case.RATE} {SAMPLES}", f"1 {REDUCTION / 1000}",
        "0", "0.0 0.0 0.0 0.0", str(sampling), "0.1", "0" if surface else "1", "0 0.0",
        "0", f"{PULSE} 1", "(1.0,0.0)", "0", "#", "0", "#",
        "1 1 1 1 0 0", "'ex' 'ss' 'ds' 'cl' 'fz' 'fh'", "0", "0", "0.0",
        "0", "0.1 0.1 0.1", str(len(nodes)), *(f"{i + 1} {n}" for i, n in enumerate(nodes)), "0", ""])
    out = {}
    with tempfile.TemporaryDirectory(prefix="qseis-") as folder:
        (Path(folder) / "in").write_text(text)
        run = subprocess.run([case.program("qseis")], cwd=folder, input="in\n", text=True, capture_output=True)
        for source, components in FILES.items():
            data = np.zeros((len(order), 3, SAMPLES))
            for k, c in enumerate(components):
                path = Path(folder) / f"{source}.t{c}"
                if not path.exists():
                    raise RuntimeError(f"QSEIS wrote no {path.name}:\n{run.stdout[-1000:]}")
                data[order, k] = np.loadtxt(path, skiprows=1)[:, 1:].T
            out[source] = data
    return out


def tensor(strike, dip, rake):
    """The moment tensor (north, east, down) of a unit double couple (Aki and Richards)."""
    s, d, r = np.radians([strike, dip, rake])
    m = np.zeros((3, 3))
    m[0, 0] = -(np.sin(d) * np.cos(r) * np.sin(2 * s) + np.sin(2 * d) * np.sin(r) * np.sin(s) ** 2)
    m[0, 1] = m[1, 0] = np.sin(d) * np.cos(r) * np.cos(2 * s) + 0.5 * np.sin(2 * d) * np.sin(r) * np.sin(2 * s)
    m[0, 2] = m[2, 0] = -(np.cos(d) * np.cos(r) * np.cos(s) + np.cos(2 * d) * np.sin(r) * np.sin(s))
    m[1, 1] = np.sin(d) * np.cos(r) * np.sin(2 * s) - np.sin(2 * d) * np.sin(r) * np.cos(s) ** 2
    m[1, 2] = m[2, 1] = -(np.cos(d) * np.cos(r) * np.sin(s) - np.cos(2 * d) * np.sin(r) * np.cos(s))
    m[2, 2] = np.sin(2 * d) * np.sin(r)
    return m


def combine(green, m, azimuth):
    """Up, north and east at the azimuths (radians) from the event, for a tensor without trace."""
    c, s, c2, s2 = np.cos(azimuth), np.sin(azimuth), np.cos(2 * azimuth), np.sin(2 * azimuth)
    half = 0.5 * (m[0, 0] - m[1, 1])
    even = {"ss": m[0, 1] * s2 + half * c2, "ds": m[0, 2] * c + m[1, 2] * s, "cl": np.full(len(c), m[2, 2])}
    odd = {"ss": m[0, 1] * c2 - half * s2, "ds": m[0, 2] * s - m[1, 2] * c}
    down, out = (sum(even[k][:, None] * green[k][:, i] for k in even) for i in (0, 1))
    clockwise = sum(odd[k][:, None] * green[k][:, 2] for k in odd)
    north = out * c[:, None] - clockwise * s[:, None]
    east = out * s[:, None] + clockwise * c[:, None]
    return np.stack([-down, north, east], axis=1)


def shaped(traces, corner, moment, shift=0.0):
    """Traces of an impulse as those of Brune's source: velocity (m/s), as the digitizer filters it
    (to 20 Hz, nothing from 24 Hz on), `shift` s later."""
    n = 2 * traces.shape[-1]
    f = np.fft.rfftfreq(n, 1 / case.RATE)
    width = PULSE / case.RATE  # of QSEIS's impulse sin^2(pi t / width) * 2 / width, from 0 to width
    x = f * width
    with np.errstate(divide="ignore", invalid="ignore"):
        pulse = np.where(x == 0, 1.0, np.sin(np.pi * x) / (np.pi * x) / (1 - x**2))
    pulse = np.where(np.isclose(x, 1.0), 0.5, pulse) * np.exp(-1j * np.pi * x)
    digitizer = 0.5 * (1 + np.cos(np.pi * np.clip((f - 20.0) / 4.0, 0, 1)))
    source = moment / (1 + 1j * f / corner) ** 2
    spectrum = np.fft.rfft(traces, n) * (source * digitizer / pulse * np.exp(-2j * np.pi * f * shift))
    return np.fft.irfft(spectrum, n)[..., : traces.shape[-1]]


def event_records(event):
    """Ground velocity (station; up, north, east; time) of an event (a row of the truth), and the
    time of the first sample of each station after the origin time (s)."""
    dx, dy = case.STATIONS.x.to_numpy() - event.x, case.STATIONS.y.to_numpy() - event.y
    distance = np.hypot(dx, dy)
    traces = combine(qseis(event.z, distance), tensor(event.strike, event.dip, event.rake), np.arctan2(dx, dy))
    return traces, distance / REDUCTION
