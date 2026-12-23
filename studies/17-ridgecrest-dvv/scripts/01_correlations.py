# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Build six daily noise correlations from complete hours, one day at a time."""
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import fft, signal
import seis

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data" / "ridgecrest-dvv"
OUT = STUDY / "results"
inv = seis.read_inventory(DATA / "stations.xml")
pairs = list(combinations_with_replacement(range(3), 2))
sos = signal.butter(4, [1, 7], fs=20, btype="bandpass", output="sos")


def stack(path):
    spool = seis.spool(path)
    # one record for each component, all with the same times
    channels = spool.get_channels().sort_values("channel")
    assert [c[-1] for c in channels.channel] == list("ENZ") and (channels.n_records == 1).all()
    assert channels.starttime.nunique() == channels.n_samples.nunique() == 1
    raw = [spool.select(channel=c)[0] for c in channels.channel]
    n = int(channels.n_samples[0]) // 144000
    if not n:
        return n, 0, None
    vel = seis.Spool(raw).remove_response(inv, output="VEL", taper_fraction=0.005,
                                          pre_filt=(0.2, 0.5, 8, 9.5))
    x = np.array([signal.resample_poly(p.data[0, :144000*n], 1, 2) for p in vel])
    x = signal.sosfiltfilt(sos, x).reshape(3, n, -1)
    rms = np.sqrt((x*x).mean(axis=-1))
    keep = ((rms > 0) & (rms <= 3*np.median(rms, axis=1, keepdims=True))).all(axis=0)
    if not keep.any():
        return n, 0, None
    # Limit transients remaining in accepted hours, then restrict the band again.
    x = signal.sosfiltfilt(sos, np.sign(x[:, keep]))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    spec = fft.rfft(x, n=144000)
    stacks = [fft.irfft((spec[i].conj()*spec[j]).mean(axis=0)) for i, j in pairs]
    return n, int(keep.sum()), np.array(stacks)[:, np.arange(-400, 401)]


start = perf_counter()
rows = []
for station in ("CLC", "SRT"):
    daily = {}
    for path in sorted((DATA / f"CI.{station}").glob("*.mseed")):
        date = path.stem.split(".")[-1]
        hours, used, corr = stack(path)
        print(station, date, used, flush=True)
        rows.append(dict(station=station, date=date, hours=hours, used=used))
        if used:
            daily[date] = corr
    np.savez(OUT / f"{station}.npz", **daily)
pd.DataFrame(rows).to_csv(OUT / "hours.csv", index=False)
pd.DataFrame([dict(seconds=perf_counter()-start, raw_hz=40, rate=20, low=1, high=7,
                   mute_factor=3, lag=20, pairs=len(pairs), one_bit=True,
                   filter_order=4, taper=0.005, pre_filter="0.2 0.5 8 9.5")]).to_csv(
    OUT / "processing.csv", index=False)
