# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The stations' answer: the depth of the soft ground from the frequency at which it answers.

The two events at a station on the soft ground over those at the rock stations: the frequency of the
largest ratio is S velocity / (4 x depth). Without the cable the user can only guess the velocity;
with it, it is the mean of the top 30 m of the nearest profile, from the blows beyond the nearer end of
the cable, or from the one on the soft ground. A profile reaches down to half the longest wave that was
picked; where that is less than 30 m its last velocity is carried on, and `reach_*` says from where.

Reads data/observed/ and data/profiles.csv. Writes results/station_depths.csv (each ground, draw and
station), results/station_ratios.csv (the ratios of the first draw) and results/station_signal.csv (how strong the
motion is over the noise at some frequencies: the least and the median of the stations and draws).
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import observed  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
FREQUENCIES = np.geomspace(0.5, 8.0, 121)
SMOOTH = 0.1  # the width of the smoothing: a standard deviation of 10 % of the frequency
TOP = 30.0  # m
SHOWN = (0.5, 1.0, 2.0, 4.0)  # Hz
LEAST = 2.0  # a largest ratio below this is no peak, as in the common rules for such ratios


def amplitudes(patch):
    """Smoothed spectra at FREQUENCIES, a row for each station."""
    spectrum = patch.dft("time", real=True)
    f, a = spectrum.get_array("ft_time"), np.abs(spectrum.data)
    f, a = f[f > 0], a[:, f > 0]
    weight = np.exp(-0.5 * (np.log(f / FREQUENCIES[:, None]) / SMOOTH) ** 2) / f  # alike on a logarithmic axis
    return np.sqrt(a**2 @ (weight / weight.sum(1, keepdims=True)).T)


def ratios(records):
    """Each station on soft ground over the mean of those on rock, the mean of the two events."""
    rock = case.STATIONS.station.str.startswith("ROCK").to_numpy()
    logs = []
    for event in case.EVENTS:
        a = np.log(amplitudes(records.stations(event)))
        logs.append(a[~rock] - a[rock].mean(0))
    return case.STATIONS[~rock], np.exp(np.mean(logs, axis=0))


def signal(name):
    """Smoothed spectra of the motion over those of the noise, at SHOWN, for blows and for events."""
    clean, rows = observed.Records(name, "clean"), []
    at = [int(np.abs(FREQUENCIES - f).argmin()) for f in SHOWN]
    for kind, sources in (("blows", case.BLOWS), ("events", case.EVENTS)):
        over = []
        for source, draw in itertools.product(sources, range(case.DRAWS)):
            still, noisy = clean.stations(source), observed.Records(name, draw).stations(source)
            over.append((amplitudes(still) / amplitudes(noisy.update(data=noisy.data - still.data)))[:, at])
        over = np.concatenate(over)
        rows += [dict(ground=name, sources=kind, frequency=f, least=o.min(), median=np.median(o)) for f, o in zip(SHOWN, over.T)]
    return rows


def mean_velocity(model, depth):
    tops = model.depth_min.to_numpy()
    thick = np.diff(np.minimum(np.r_[tops, np.inf], depth))
    return depth / np.sum(thick / model.vs.to_numpy())


def main():
    profiles = pd.read_csv(STUDY / "data" / "profiles.csv")
    profiles = dict(iter(profiles.groupby(["ground", "draw", "blows", "window", "x"])))
    rows, shown = [], []
    for name in case.GROUNDS:
        for draw in range(case.DRAWS):
            stations, ratio = ratios(observed.Records(name, draw))
            for s, r in zip(stations.itertuples(), ratio):
                k = r.argmax()
                row = dict(ground=name, draw=draw, station=s.station, x=s.x, ratio=r[k],
                           frequency=FREQUENCIES[k] if r[k] >= LEAST else np.nan)
                for guess, v in zip(("least", "most"), case.SOFT_GUESS):
                    row[f"depth_guess_{guess}"] = v / 4 / row["frequency"]
                for blows, w in itertools.product(("near", "inside"), case.WINDOWS):
                    centres = np.array([k[-1] for k in profiles if k[:4] == (name, draw, blows, w)])
                    if len(centres):
                        model = profiles[name, draw, blows, w, centres[np.abs(centres - s.x).argmin()]]
                        row[f"reach_{blows}_{w:.0f}"] = model.depth_min.max()
                        row[f"velocity_{blows}_{w:.0f}"] = mean_velocity(model, TOP)
                        row[f"depth_{blows}_{w:.0f}"] = row[f"velocity_{blows}_{w:.0f}"] / 4 / row["frequency"]
                rows.append(row)
                if draw == 0:
                    shown.append(pd.DataFrame(dict(ground=name, station=s.station, frequency=FREQUENCIES, ratio=r)))
    rows = pd.DataFrame(rows)
    rows.round(3).to_csv(STUDY / "results" / "station_depths.csv", index=False)
    pd.concat(shown).round(4).to_csv(STUDY / "results" / "station_ratios.csv", index=False)
    heard = pd.DataFrame([r for name in case.GROUNDS for r in signal(name)]).round(2)
    heard.to_csv(STUDY / "results" / "station_signal.csv", index=False)
    print(heard.to_string())
    print(rows.groupby(["ground", "station"]).median(numeric_only=True).round(2).to_string())


if __name__ == "__main__":
    main()
