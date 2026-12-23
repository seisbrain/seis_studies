# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user measures: ML, Mw, corner frequency and stress drop of every event and draw.

The causes one by one: the clean records, with noise, with the sites, with both, and with both but
all events 10 km too deep. Writes results/sources.csv (the truth; its `ml` is the mean of ObsPy's
ML of the 12 stations from the clean records), sites.csv (what was drawn), and,
not committed, results/ml.parquet, stations.parquet (each fit) and fits.parquet (each event).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import recording  # noqa: E402
import reference  # noqa: E402
from seis import source  # noqa: E402
from synthetic import call  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
PATTERN = r"\be\d\d\b"
Q = 400.0  # of S in the layer of the sources: what a user would take for a fixed t*
QUANTITIES = ["mw", "fc", "stress_drop"]
stations = case.station_table()
model = case.velocity_model()
events = recording.EVENTS
short = {"smi:local/" + e: e for e in events.event}


def local(records, labels):
    """ML with the default least signal-to-noise ratio and without any."""
    out = []
    for depth, group in events.groupby("depth"):
        wa = source.wood_anderson(recording.stream(records, group))
        given = recording.catalog(group, labels["too_deep"])
        for min_snr in (2.0, 0.0):
            found, named = call(lambda: source.local_magnitudes(given, stations, wa, min_snr=min_snr), list(group.event), PATTERN)
            m = found.magnitudes.query("magnitude_type == 'ML'").set_index("event_id")
            rows = m.reindex("smi:local/" + group.event)
            kept = found.amplitudes.groupby("event_id").station.nunique()
            out.append(pd.DataFrame(dict(labels, min_snr=min_snr, event=group.event.to_numpy(), ml=rows.mag.to_numpy(float),
                                         uncertainty=rows.mag_uncertainty.to_numpy(float), kept=kept.reindex(rows.index).fillna(0).to_numpy(int),
                                         warnings=group.event.map(named).to_numpy())))
    return out


def spectral(records, labels):
    """The averages of three ways to fit: the defaults; without the fits whose t* is at a bound;
    and t* fixed to the travel time over Q, one station at a time."""
    out, each = [], []
    for depth, group in events.groupby("depth"):
        given = recording.catalog(group, labels["too_deep"])
        names = list(group.event)

        def fit(chosen, **options):
            return source.fit_spectra(given, stations, model, chosen, **options)

        def fixed():
            parts = []
            for station in case.STATIONS.station:
                chosen = spectra.select(station=station)
                t_star = float(free.travel_time[free.station == station].median() / Q)
                parts.append(fit(chosen, t_star_min=t_star, t_star_max=t_star))
            return pd.concat(parts, ignore_index=True)

        spectra = source.spectra(given, recording.stream(records, group), freqmin=case.BAND[0], freqmax=case.BAND[1])
        free, named = call(lambda: fit(spectra), names, PATTERN)
        fixed_fits, fixed_named = call(fixed, names, PATTERN)
        ways = {"default": (free, named), "not at a bound": (free[~free.t_star_at_bound], named), "t* fixed": (fixed_fits, fixed_named)}
        for way, (fits, before) in ways.items():
            average, after = call(lambda: source.source_parameters(fits), names, PATTERN)
            rows = average.set_index("event_id").reindex("smi:local/" + group.event)
            table = pd.DataFrame(dict(labels, way=way, event=group.event.to_numpy(), stations=rows.n_stations.fillna(0).to_numpy(int)))
            for q in QUANTITIES:
                for c in (q, f"{q}_lower", f"{q}_upper"):
                    table[c] = rows[c].to_numpy(float)
            table["warnings"] = [" ".join(sorted({*before[e].split(), *after[e].split()})) for e in group.event]
            out.append(table)
            each.append(fits.assign(**labels, way=way, event=fits.event_id.map(short))[
                [*labels, "way", "event", "station", "status", "snr", "mw", "fc", "t_star", "stress_drop", "t_star_at_bound"]])
    return out, each


ground = recording.ground()
sites, ml, averages, fits = [], [], [], []
for number in range(1, case.DRAWS + 1):
    site, noise = recording.draw(number)
    sites.append(site)
    causes = {"noise": (None, noise, 0.0), "sites": (site, None, 0.0), "both": (site, noise, 0.0), "too deep": (site, noise, case.TOO_DEEP)}
    if number == 1:
        causes = {"none": (None, None, 0.0)} | causes
    for cause, (s, n, too_deep) in causes.items():
        records = recording.recorded(ground, s, n)
        labels = dict(cause=cause, draw=number, too_deep=too_deep)
        ml += local(records, labels)
        a, f = spectral(records, labels)
        averages += a
        fits += f
    print("draw", number, "of", case.DRAWS, flush=True)

clean = reference.channel_ml(recording.recorded(ground)).groupby("event").ml.mean()
events.assign(ml=events.event.map(clean).round(4)).to_csv(STUDY / "results" / "sources.csv", index=False)
pd.concat(sites).round(4).to_csv(STUDY / "results" / "sites.csv", index=False)
pd.concat(ml, ignore_index=True).to_parquet(STUDY / "results" / "ml.parquet")
pd.concat(averages, ignore_index=True).to_parquet(STUDY / "results" / "fits.parquet")
pd.concat(fits, ignore_index=True).to_parquet(STUDY / "results" / "stations.parquet")
