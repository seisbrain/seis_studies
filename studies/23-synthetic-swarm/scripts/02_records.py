# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records of each swarm: two days of counts at 8 stations, as miniSEED files.

    data/records/<draw>/<day>-<station>.mseed    the day before the swarm, and that of it
    data/records/00/...                          the baseline: draw 1 with a tenth of the noise
    data/stations.xml                            the stations with their response

The waves are of the original QSEIS (waves.py), the noise is made here, and ObsPy writes the files.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
from obspy.core.inventory import Channel, Inventory, Network, Response, Site, Station

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import waves  # noqa: E402

DAY = round(86400 * case.RATE)
TRUTH = pd.read_csv(case.STUDY / "results" / "truth.csv", parse_dates=["time"])


def waveforms(draw):
    """Ground velocity (event, station, component, time) and the start after each origin time (s),
    kept in data/waves/ and made again only if the events, the stations or the velocities have changed."""
    events = TRUTH[TRUTH.draw == draw]
    key = np.concatenate([np.ravel(part) for part in (events[["x", "y", "z", "strike", "dip", "rake"]],
                                                      case.STATIONS[["x", "y"]], case.TRUE_MODEL, case.RATE)])
    path = case.WORK / "waves" / f"{draw:02d}.npz"
    if path.exists():
        with np.load(path) as kept:
            if np.array_equal(kept["key"], key):
                return events, kept["traces"], kept["start"]
    with ThreadPoolExecutor(case.WORKERS) as pool:
        made = list(pool.map(waves.event_records, events.itertuples()))
    traces, start = np.array([m[0] for m in made], np.float32), np.array([m[1] for m in made])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, traces=traces, start=start, key=key)
    return events, traces, start


def noise(station, rng):
    """Two days of noise (m/s) on three components: swell at 0.2 Hz, people from 1 Hz on, who are
    louder by day, and bursts, such as traffic."""
    n = 2 * DAY
    f = np.fft.rfftfreq(n, 1 / case.RATE)
    people = np.where(f > 1, 1 / np.sqrt(np.maximum(f, 1)), f) * (0.5 * (1 + np.cos(np.pi * np.clip((f - 20) / 4, 0, 1))))
    people /= np.sqrt((people[(f >= 1) & (f <= 10)] ** 2).sum() * 2) / n
    swell = np.exp(-(((f - 0.2) / 0.05) ** 2))
    swell /= np.sqrt((swell**2).sum() * 2) / n
    t = np.arange(n) / case.RATE
    loud = case.by_day(t / 3600)
    out = np.empty((3, n), np.float32)
    for c in range(3):
        white = np.fft.rfft(rng.normal(size=n)) / np.sqrt(n)
        out[c] = station.noise * loud * np.fft.irfft(white * people, n) + 5e-7 * np.fft.irfft(white * swell, n)
    at = rng.uniform(0, 2 * 86400, rng.poisson(48 * station.bursts))
    for start in at[rng.uniform(size=len(at)) < case.by_day(at / 3600) - 0.5]:
        length, middle, size = rng.uniform(3, 20), rng.uniform(3, 12), np.exp(rng.uniform(np.log(3), np.log(10)))
        i, j = int(max(start - length, 0) * case.RATE), int(min(start + length, 2 * 86400) * case.RATE)
        g = np.fft.rfftfreq(j - i, 1 / case.RATE)
        band = np.exp(-(((g - middle) / (0.2 * middle)) ** 2))
        shape = np.exp(-((2 * (t[i:j] - start) / length) ** 2))
        for c in range(3):
            burst = np.fft.irfft(np.fft.rfft(rng.normal(size=j - i)) * band, j - i)
            out[c, i:j] += station.noise * size * rng.uniform(0.5, 1.5) * shape * burst / burst.std()
    return out


def write(folder, station, counts):
    """The two days of a station, without the samples of its gap."""
    first = case.START - pd.Timedelta(days=1)
    gap = case.GAPS.get(station)
    for day, name in enumerate(("before", "swarm")):
        pieces = [(day * DAY, (day + 1) * DAY)]
        if day and gap:
            stop, go = (DAY + round(h * 3600 * case.RATE) for h in gap)
            pieces = [(DAY, stop), (go, 2 * DAY)]
        stream = obspy.Stream(
            obspy.Trace(counts[c, i:j], {"network": "XX", "station": station, "channel": "HH" + "ZNE"[c],
                                         "sampling_rate": case.RATE,
                                         "starttime": obspy.UTCDateTime(first.isoformat()) + i / case.RATE})
            for c in range(3) for i, j in pieces)
        stream.write(str(folder / f"{name}-{station}.mseed"), format="MSEED", encoding="STEIM2", reclen=4096)


def records(draw, folder, factor):
    """Events and noise together, in counts."""
    events, traces, start = waveforms(draw)
    folder.mkdir(parents=True, exist_ok=True)
    origin = (events.time - (case.START - pd.Timedelta(days=1))).dt.total_seconds().to_numpy()
    moment = case.moment(events.magnitude)

    def one(k):
        station = case.STATIONS.iloc[k]
        data = factor * noise(station, np.random.default_rng([case.SEED, 2, draw, k]))
        at = (origin + start[:, k]) * case.RATE
        first = np.ceil(at).astype(int)  # the first sample after the start of the trace
        for e in range(len(events)):
            shift = (at[e] - first[e]) / case.RATE  # (up to a sample earlier)
            wave = waves.shaped(traces[e, k].astype(float), events.corner.iloc[e], moment[e], shift)
            part = data[:, first[e] : first[e] + wave.shape[-1]]
            part += wave[:, : part.shape[1]]
        counts = np.rint(data * case.GAIN)
        assert abs(counts).max() < 2**23, "beyond a digitizer of 24 bits"
        write(folder, station.station, counts.astype(np.int32))

    with ThreadPoolExecutor(min(3, case.WORKERS)) as pool:  # (each takes some 0.7 GB)
        list(pool.map(one, range(len(case.STATIONS))))


def stations():
    """StationXML with the response of a broadband sensor, flat where the study looks."""
    response = Response.from_paz([0j, 0j], [-0.037 + 0.037j, -0.037 - 0.037j], case.GAIN, input_units="M/S",
                                 output_units="COUNTS")
    latitude, longitude = case.to_latlon(case.STATIONS.x, case.STATIONS.y)
    start = obspy.UTCDateTime(case.START.isoformat()) - 30 * 86400
    rows = []
    for s, lat, lon in zip(case.STATIONS.station, latitude, longitude):
        channels = [Channel("HH" + c, "", lat, lon, 0.0, 0.0, azimuth=a, dip=d, sample_rate=case.RATE,
                            start_date=start, response=response) for c, a, d in (("Z", 0, -90), ("N", 0, 0), ("E", 90, 0))]
        rows.append(Station(s, lat, lon, 0.0, channels=channels, site=Site("made up"), start_date=start))
    Inventory([Network("XX", stations=rows, start_date=start)], source="made up").write(
        str(case.WORK / "stations.xml"), format="STATIONXML")


if __name__ == "__main__":
    case.WORK.mkdir(parents=True, exist_ok=True)
    stations()
    records(1, case.WORK / "records" / "00", 0.1 * case.NOISE)
    for draw in range(1, case.DRAWS + 1):
        records(draw, case.WORK / "records" / f"{draw:02d}", case.NOISE)
        print("draw", draw, "written", flush=True)
