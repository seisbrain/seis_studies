# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The authors' way of detection at this study's 8 stations, written from the text of their supplement.

Each known event is a template: 2.5 s of the vertical (or S minus P, if less) and 4 s of both horizontals,
from 0.5 s before the network's P and S picks. A waveform counts if its largest sample is more than 5 times
the root mean square of the 4 s before P (they name the ratio, not how to take it), a template if it has 12
waveforms or more. The correlations with a day of records are moved back by the travel times and averaged; an
event is where the mean is above so many median absolute deviations (MAD) of the day. Of detections less than
2 s apart the one with the largest mean stays (events.py).

Then the same known events with seis's windows in place of theirs, 1 s before to 8 s after P on all three
components, to see whether the windows or the averaging makes the difference.

data/measured/detections/{authors,authors wide}.pkl: the peaks above LEAST deviations in the records, in the same
with the correlations of each station moved by a time of its own, and in the records reversed in time."""

import pickle
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.fft

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import APART, DAYS, DETECT, END, MEASURED, OUT, RATE, START, WINDOW, known, records, seconds  # noqa: E402

LEAST = 8.0
P_LENGTH, S_LENGTH, WIDE = int(2.5 * RATE), int(4.0 * RATE), int((WINDOW["pre"] + WINDOW["post"]) * RATE)
BLOCK, MANY = 2**14, 16  # samples of one transform, and transforms at a time
CODES = [s.split(".")[1] for s in DETECT]


def continuous(folder, begin, end):
    """The records of each channel on one grid from `begin`, with zeros in the gaps, as the authors had them."""
    out = {}
    for patch in records(folder, DETECT):
        key = str(patch.get_array("station")[0]), str(patch.get_array("channel")[0])[-1]
        x = out.setdefault(key, np.zeros(int((end - begin).total_seconds() * RATE), np.float32))
        first = round((seconds([patch.get_coord("time").min()])[0] - seconds([begin])[0]) * RATE)
        if first >= len(x) or first + patch.shape[-1] <= 0:
            continue
        data = np.asarray(patch.data)[0]
        a, b = max(first, 0), min(first + len(data), len(x))
        x[a:b] = data[a - first:b - first]
    return out


def templates(x, wide=False):
    """The waveforms of each known event: (station, component, moveout in samples, waveform)."""
    tables = known()
    origins = tables.origins.query("preferred").set_index("event_id").time
    picks = tables.picks[tables.picks.station.isin(CODES) & tables.picks.phase_hint.isin(["P", "S"])]
    picks = picks.sort_values("time").drop_duplicates(["event_id", "station", "phase_hint"])
    picks = picks.assign(at=np.round(seconds(picks.time) * RATE).astype(int))
    out, lead = {}, int((WINDOW["pre"] if wide else 0.5) * RATE)
    for event, rows in picks.groupby("event_id"):
        origin, waves = round(seconds([origins[event]])[0] * RATE), []
        at = rows.set_index(["station", "phase_hint"])["at"]
        for (station, phase), k in at.items():
            p, s = at.get((station, "P")), at.get((station, "S"))
            if p is None or p < 4 * RATE or (wide and phase == "S"):
                continue
            length = WIDE if wide else S_LENGTH if phase == "S" else P_LENGTH if s is None else min(P_LENGTH, s - p)
            for component in [c for (n, c) in x if n == station and (wide or (c == "Z") == (phase == "P"))]:
                wave = x[station, component][k - lead:k - lead + length].astype(float)
                noise = x[station, component][p - int(4 * RATE):p].astype(float)
                if len(wave) == length and np.abs(wave).max() > 5 * np.sqrt((noise**2).mean()) > 0:
                    waves.append((station, component, k - lead - origin, wave))
        if len(waves) >= 12:
            out[event] = waves
    return out


def one_over_size(x, n, piece=2**15):
    """One over the root of the summed squares of each window of `n` samples about its mean; 0 in a gap."""
    out = np.zeros(len(x) - n + 1, np.float32)
    for i in range(0, len(out), piece):  # pieces that fit the processor's cache
        part = x[i:i + piece + n - 1].astype(float)
        one, two = np.zeros(len(part) + 1), np.zeros(len(part) + 1)
        np.cumsum(part, out=one[1:]), np.cumsum(part * part, out=two[1:])
        squares = two[n:] - two[:-n] - (one[n:] - one[:-n]) ** 2 / n
        # (in counts squared, of which the quietest station has some 1000)
        out[i:i + piece] = np.where(squares > 1e-3, 1 / np.sqrt(np.maximum(squares, 1e-3)), 0)
    return out


class Day:
    """A day of records, transformed once for all templates."""

    def __init__(self, x, wide):
        self.x = x
        self.n = len(next(iter(x.values())))
        self.step = BLOCK - WIDE
        self.F = {k: np.array([scipy.fft.rfft(v[a:a + BLOCK], BLOCK) for a in range(0, self.n, self.step)]) for k, v in x.items()}
        self.size = {(k, m): one_over_size(v, m) for k, v in x.items()
                     for m in [WIDE if wide else P_LENGTH if k[1] == "Z" else S_LENGTH]}

    def correlation(self, key, wave, out):
        """The normalized correlation of a waveform with the day, written into `out`."""
        m, F = len(wave), self.F[key]
        h = wave - wave.mean()
        H = np.conj(scipy.fft.rfft((h / np.sqrt((h * h).sum())).astype(np.float32), BLOCK))
        for j in range(0, len(F), MANY):
            part = scipy.fft.irfft(F[j:j + MANY] * H, BLOCK, axis=1)[:, :self.step].ravel()
            at = slice(j * self.step, min(j * self.step + len(part), self.n))
            out[at] = part[:at.stop - at.start]
        size = self.size.get((key, m))
        size = one_over_size(self.x[key], m) if size is None else size
        out[:len(size)] *= size
        out[len(size):] = 0

    def peaks(self, item, moved):
        """Where the mean correlation of a template is above LEAST deviations, for each set of `moved` times."""
        event, waves = item
        stacks, c = np.zeros((len(moved), self.n), np.float32), np.empty(self.n, np.float32)
        for station, component, moveout, wave in waves:
            self.correlation((station, component), wave, c)
            for stack, apart in zip(stacks, moved, strict=True):
                k = (moveout + CODES.index(station) * apart) % self.n  # the end of the day meets its beginning
                stack[:self.n - k] += c[k:]
                stack[self.n - k:] += c[:k]
        rows = []
        for i, stack in enumerate(stacks):
            stack /= len(waves)
            some = stack[::5]  # enough of them for a median
            mad = np.median(np.abs(some - np.median(some)))
            j = np.flatnonzero((stack[1:-1] > LEAST * mad) & (stack[1:-1] >= stack[:-2]) & (stack[1:-1] > stack[2:])) + 1
            rows.append(pd.DataFrame({"moved": i, "template": event, "sample": j, "mean": stack[j], "ratio": stack[j] / mad}))
        return pd.concat(rows)


if __name__ == "__main__":
    (MEASURED / "detections").mkdir(exist_ok=True)
    x, rows = continuous("days", START, END), []
    theirs = templates(x)
    wide_too = {k: v for k, v in templates(x, wide=True).items() if k in theirs}
    x = None
    for way, wide, made in (("authors", False, theirs), ("authors wide", True, wide_too)):
        kept = {}
        rows.append({"way": way, "known_events": len(known().events), "templates": len(made),
                     "waveforms_median": float(np.median([len(w) for w in made.values()]))})
        print(way, rows[-1], flush=True)
        for name, moved in (("days", [0, *(round(a * RATE) for a in APART)]), ("reversed", [0])):
            begin, found = time.time(), []
            for i, first in enumerate(DAYS):
                day = Day(continuous(name, first, min(first + pd.Timedelta("1D"), END)), wide)
                with ThreadPoolExecutor(8) as threads:  # each needs some 0.1 GB
                    part = pd.concat(threads.map(lambda item, d=day, m=moved: d.peaks(item, m), made.items()))
                day = None  # before the next one is read
                found.append(part.assign(time=START + pd.to_timedelta(i * 86400 + part["sample"] / RATE, "s")))
            kept[name] = pd.concat(found, ignore_index=True)
            print(name, len(kept[name]), "peaks", f"{time.time() - begin:.0f} s",
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
        (MEASURED / "detections" / f"{way}.pkl").write_bytes(pickle.dumps(kept))
    pd.DataFrame(rows).to_csv(OUT / "authors_templates.csv", index=False)
