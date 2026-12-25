# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Is the difference of one component spectrum rounding? For scripts/46_oracle_sourcespec.py.

`rounding` changes every sample of the record by one unit in its last place, up or down at random, gives
the same changed record to seis and to SourceSpec, and measures how far each program's own value moves
from what it gave on the record as it is."""

import numpy as np
import sourcespec_oracle as sso
from obspy import Stream

DRAWS = 20


def rounding(source, tables, trace, window, spectra):
    """`window`: a row of 46's table of windows (its station, channel, kind and the frequency of its
    largest difference); `trace`: the record of velocity that both programs were given."""

    def both(data):
        tr = trace.copy()
        tr.data = data
        spec = sso.arrays(source.spectra(tables, Stream([tr])))
        k = np.flatnonzero(~spec.combined & (spec.channel == window.channel) & (spec.location == window.location)
                           & (spec.station == window.station) & (spec.event_id == window.event_id))
        assert len(k) == 1
        k, rate = k[0], tr.stats.sampling_rate
        start = np.datetime64(tr.stats.starttime.ns, "ns")
        first = sso.sample(sso._seconds(getattr(spec, f"{window.kind}_start")[k], start), rate)
        s = sso.window_spectrum(np.asarray(data, float), rate, first, int(spec.n_samples[k]), spectra["frequency_min"],
                                spectra["frequency_max"], spectra["taper"])
        theirs = sso.smooth_on(s.freq, s.data, spectra["smooth_width"], spec.frequency)[1]
        return spec.frequency, np.asarray(getattr(spec, window.kind)[k], float), theirs, float(s.freq[0])

    data = np.asarray(trace.data, float)
    grid, ours, theirs, first_frequency = both(data)
    at = int(np.argmin(abs(grid - window.relative_frequency)))
    difference = abs(ours[at] - theirs[at]) / abs(theirs[at])
    assert difference == window.relative, (difference, window.relative)  # the run's own difference
    rng = np.random.default_rng(0)
    moved = {"seis": [], "SourceSpec": []}
    elsewhere = 0.0
    for _ in range(DRAWS):
        _, a, b, _ = both(np.nextafter(data, np.where(rng.integers(0, 2, len(data)) == 1, np.inf, -np.inf)))
        for name, new, old in (("seis", a, ours), ("SourceSpec", b, theirs)):
            r = abs(new - old) / abs(old)
            moved[name].append(float(r[at]))
            elsewhere = max(elsewhere, float(np.nanmax(np.delete(r, at))))
    return dict(shown=all(max(v) >= difference for v in moved.values()), draws=DRAWS, frequency=float(grid[at]), first_frequency_of_the_window=first_frequency, difference=difference,
                seis=float(ours[at]), sourcespec=float(theirs[at]), value_over_the_largest=float(ours[at] / np.nanmax(ours)),
                next_value_over_this=float(ours[at + 1] / ours[at]),
                largest_move={k: max(v) for k, v in moved.items()}, median_move={k: float(np.median(v)) for k, v in moved.items()},
                largest_move_at_the_other_frequencies=elsewhere,
                moves={k: sorted(v) for k, v in moved.items()})
