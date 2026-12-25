# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Do waves computed without the panel tell a collapse, a blast and a slip apart? In the section only:
an idea is tested, and no program.

A source has three numbers there: stretch along (xx), stretch up (zz) and shear (xz). The records with
the panel, at the places of the eight surface stations, are fitted with the waves of the layers without
it by plain least squares, at the true place and time. The source found gets the name of the kind it is
most like: the cosine of the angle between them, for a slip that of the nearest one.

Baseline: a source without the panel and without noise must come back within 1 %. As data and waves of
the same simulation would give that whatever the program does, the data are those of the check with
smaller elements. Writes results/{kinds,kinds_named,kinds_events,kinds_baseline}.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import waves  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
SIZE = np.array([1.0, 1.0, np.sqrt(2.0)])  # xz counts twice in the length of a tensor
STATIONS = slice(0, (case.STATIONS.station.str[0] == "S").sum())
PAD = 1.0  # s of zeros on both sides, as slow pulses begin earlier


def shaped(name, peak):
    """A run with a pulse whose spectrum peaks at `peak` (Hz), as one row."""
    motion, t = waves.load(name)
    step = t[1] - t[0]
    n = int(PAD / step)
    x = np.pad(motion[:, STATIONS].astype(float), ((0, 0), (0, 0), (n, n)))
    f = np.fft.rfftfreq(x.shape[2], step)
    ratio = (case.FREQUENCY / peak) ** 3 * np.exp(-(f**2) * (1 / peak**2 - 1 / case.FREQUENCY**2))
    # (cut before the end of the record can be felt)
    return np.fft.irfft(np.fft.rfft(x) * ratio, x.shape[2])[..., :-n - int(1.0 / peak / step)]


def kinds(depth):
    """The kinds of source, slip in both directions, in the rock at this depth, each of length 1."""
    rock = case.LAYERS[case.LAYERS.depth_min <= depth].iloc[-1]
    mu, stiff = rock.density * rock.vs**2, rock.density * rock.vp**2
    dip = np.radians(60.0)
    out = {"collapse": -np.array([stiff - 2 * mu, stiff, 0.0]), "blast": np.array([1.0, 1.0, 0.0])}
    out["slip down"] = np.array([np.sin(2 * dip), -np.sin(2 * dip), -np.cos(2 * dip)])  # (the rock above the fault goes down)
    out["slip up"] = -out["slip down"]
    return {k: m / np.linalg.norm(m * SIZE) for k, m in out.items()}


def name_of(m, known):
    """The kind that the source m is most like, and how much (cosine)."""
    unit = m / np.linalg.norm(m * SIZE)
    like = {k: float((unit * known[k] * SIZE**2).sum()) for k in ("collapse", "blast")}
    # the nearest slip is the part of m without a change of volume
    even = unit - unit[:2].mean() * np.array([1.0, 1.0, 0.0])
    like["slip"] = float(np.linalg.norm(even * SIZE))
    best = max(like, key=like.get)
    return best, like[best]


def fit(data, green):
    return np.linalg.lstsq(green.reshape(3, -1).T, data.ravel(), rcond=None)[0]


base = []
for peak in case.PULSES:
    green = np.array([shaped(f"sources below 40 {p} solid", peak) for p in ("xx", "zz", "xz")])
    found = fit(shaped("sources below 40 zz solid, smaller elements", peak), green)
    base.append(dict(pulse=peak, xx=found[0], zz=found[1], xz=found[2], off=np.linalg.norm((found - [0, 1, 0]) * SIZE)))
base = pd.DataFrame(base)
base.round(6).to_csv(STUDY / "results" / "kinds_baseline.csv", index=False)
print(base)
if base.off.max() > 0.01:
    raise SystemExit("the source does not come back within 1 % without panel and noise")

rows = []
for n, (place, (_, depth)) in enumerate(case.SOURCES.items()):
    known = kinds(depth)
    side, distance = place.split()
    for peak in case.PULSES:
        green, real = (np.array([shaped(f"sources {place} {p} {g}", peak) for p in ("xx", "zz", "xz")]) for g in ("solid", "panel"))
        for ground, true in (("panel", real), ("solid", green)):
            for kind, m in known.items():
                clean = np.tensordot(m, true, 1)
                for draw in range(0, case.DRAWS + 1):  # 0: without noise
                    rng = np.random.default_rng([case.SEED, 4, n, draw])
                    noise = rng.normal(size=clean.shape)
                    f = np.fft.rfftfreq(clean.shape[2], 1e-3)
                    noise = np.fft.irfft(np.fft.rfft(noise) * np.exp(-((f / (2 * peak)) ** 4)), clean.shape[2])
                    data = clean + (draw > 0) * case.SOURCE_NOISE * np.abs(clean).max() * noise / noise.std()
                    found = fit(data, green)
                    named, like = name_of(found, known)
                    left = data - np.tensordot(found, green, 1)
                    rows.append(dict(ground=ground, side=side, distance=float(distance), pulse=peak, kind=kind, draw=draw, named=named,
                                     like=like, size=np.linalg.norm(found * SIZE), misfit=(left**2).sum() / (data**2).sum()))
table = pd.DataFrame(rows)
table["right"] = table.named == table.kind.str.split().str[0]
table[table.draw <= 1].round(4).to_csv(STUDY / "results" / "kinds_events.csv", index=False)
by = ["ground", "pulse", "kind", "side"]
out = table[table.draw > 0].groupby(by, sort=False).agg(fits=("right", "size"), right=("right", "sum"), share=("right", "mean"),
                                                        misfit=("misfit", "median"), size=("size", "median")).reset_index()
wrong = table[(table.draw > 0) & ~table.right].groupby(by, sort=False).named.agg(lambda s: s.value_counts().index[0])
out = out.merge(wrong.rename("mostly_named").reset_index(), on=by, how="left")
out.round(4).to_csv(STUDY / "results" / "kinds.csv", index=False)
print(out.round(2).to_string())
# Turned round: of the sources that got a name, what they were (as many of each kind were there)
turned = pd.crosstab([table[table.draw > 0][c] for c in ("ground", "pulse", "side", "named")], table[table.draw > 0].kind).reset_index()
turned.to_csv(STUDY / "results" / "kinds_named.csv", index=False)
print(turned.to_string())
