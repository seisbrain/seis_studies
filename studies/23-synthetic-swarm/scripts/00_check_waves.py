# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Are the waves right? QSEIS as waves.py runs it, against two things that know nothing of it:

- the exact solution for a double couple in a whole space without layers and attenuation (Aki and
  Richards 2002, equation 4.29);
- hspec96 of Computer Programs in Seismology, in the layers of the study without their attenuation,
  as the two programs do not let it slow the waves alike.

Writes results/waves_check.json, and stops if they do not agree.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import waves  # noqa: E402
from seis.test.reference import hspec96  # noqa: E402  (runs the original program)

DEPTH, DISTANCES, AZIMUTHS = 6000.0, np.array([5000.0, 12000.0, 29000.0]), np.radians([25.0, 140.0, 300.0])
CORNER, MOMENT = 8.0, 1e13
M = waves.tensor(30, 65, -20)
N = 4096
F = np.fft.rfftfreq(N, 1 / case.RATE)
W = 2 * np.pi * F
DIGITIZER = 0.5 * (1 + np.cos(np.pi * np.clip((F - 20) / 4, 0, 1)))
SOURCE = MOMENT / (1 + 1j * F / CORNER) ** 2 * DIGITIZER


def of_qseis(model, surface):
    green = waves.qseis(DEPTH, DISTANCES, model, surface)
    return waves.shaped(waves.combine(green, M, AZIMUTHS), CORNER, MOMENT)


def exact(vp, vs, density):
    """Velocity (up, north, east) by the closed form, in the frequency domain."""
    out = []
    iw = np.where(W == 0, 1, 1j * W)
    for d, a in zip(DISTANCES, AZIMUTHS):
        place = np.array([d * np.cos(a), d * np.sin(a), -DEPTH])  # north, east, down
        r = np.linalg.norm(place)
        g, same = place / r, np.eye(3)
        rate, moment = SOURCE, SOURCE / iw
        p_wave, s_wave = np.exp(-iw * r / vp), np.exp(-iw * r / vs)

        def ramp(v):  # the integral of tau exp(-i w tau) from r / v on
            return (r / v / iw + 1 / iw**2) * np.exp(-iw * r / v)
        near = (ramp(vp) - ramp(vs)) * moment
        u = np.zeros((3, len(F)), complex)
        for i, p, q in np.ndindex(3, 3, 3):
            ggg = g[i] * g[p] * g[q]
            three = g[i] * same[p, q] + g[p] * same[i, q] + g[q] * same[i, p]
            u[i] += M[p, q] / (4 * np.pi * density) * (
                (15 * ggg - 3 * three) / r**4 * near
                + (6 * ggg - three) / (vp**2 * r**2) * moment * p_wave
                - (6 * ggg - three - g[q] * same[i, p]) / (vs**2 * r**2) * moment * s_wave
                + ggg / (vp**3 * r) * rate * p_wave
                - (ggg - same[i, p] * g[q]) / (vs**3 * r) * rate * s_wave)
        velocity = u * iw * np.exp(2j * np.pi * F * d / waves.REDUCTION)
        velocity[:, 0] = 0
        t = np.fft.irfft(velocity, N) * case.RATE
        out.append([-t[2], t[0], t[1]])
    return np.array(out)[..., : waves.SAMPLES]


def of_hspec96(model):
    run = hspec96.compute_arrays(model, source_depths=[DEPTH], distances=DISTANCES, sampling_rate=case.RATE,
                                 duration=(N // 2 - 1) / case.RATE, timeout=1800)
    names, out = run["components"], []
    fade = np.ones(N)  # the static offset at the end of a trace is faded out
    fade[N // 4 : N // 2], fade[N // 2 :] = np.cos(np.linspace(0, np.pi / 2, N // 4)) ** 2, 0
    for k, a in enumerate(AZIMUTHS):
        step = {c: run["data"][0, 0, k, i] for i, c in enumerate(names)}
        half = 0.5 * (M[0, 0] - M[1, 1])
        two, one = half * np.cos(2 * a) + M[0, 1] * np.sin(2 * a), M[0, 2] * np.cos(a) + M[1, 2] * np.sin(a)
        up, outward = (two * step[c + "SS"] + one * step[c + "DS"] + 0.5 * M[2, 2] * step[c + "DD"] for c in "ZR")
        clockwise = ((half * np.sin(2 * a) - M[0, 1] * np.cos(2 * a)) * step["TSS"]
                     + (M[0, 2] * np.sin(a) - M[1, 2] * np.cos(a)) * step["TDS"])
        rows = [up, outward * np.cos(a) - clockwise * np.sin(a), outward * np.sin(a) + clockwise * np.cos(a)]
        late = DISTANCES[k] / waves.REDUCTION - run["t0"][0, 0, k]
        spectrum = np.fft.rfft(np.pad(rows, ((0, 0), (0, N // 2))) * fade) * 1j * W * SOURCE * np.exp(1j * W * late)
        out.append(np.fft.irfft(spectrum, N))
    return np.array(out)[..., : waves.SAMPLES]


def compared(ours, theirs):
    return [{"distance": float(d),
             "largest_difference": float(np.abs(a - b).max() / np.abs(b).max()),
             "correlation": float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())),
             "amplitude_ratio": float(np.sqrt((a**2).sum() / (b**2).sum()))}
            for d, a, b in zip(DISTANCES, ours, theirs)]


rock = pd.DataFrame({"depth_min": [0.0], "vp": [5900.0], "vs": [3400.0], "density": [2700.0], "qp": [1e5], "qs": [1e5]})
layers = case.TRUE_MODEL.assign(qp=1e4, qs=1e4)
result = {"whole space, exact": compared(of_qseis(rock, False), exact(5900.0, 3400.0, 2700.0)),
          "layers, hspec96": compared(of_qseis(layers, True), of_hspec96(layers))}
(case.STUDY / "results" / "waves_check.json").write_text(json.dumps(
    {k: [{n: round(x, 5) for n, x in row.items()} for row in v] for k, v in result.items()}, indent=1) + "\n")
print(json.dumps(result, indent=1))
bad = [k for k, v in result.items() if min(r["correlation"] for r in v) < 0.995]
if bad:
    raise SystemExit(f"QSEIS does not agree: {bad}")
