# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Is the difference of one component spectrum rounding? For scripts/46_oracle_sourcespec.py.

`rounding` changes every sample of the record by one unit in its last place, up or down at random, gives
the same changed record to seis and to SourceSpec, and takes the difference between the two programs, with
its sign, on each changed record. Rounding has another size and sign on each of them. A cause that has
nothing to do with rounding leaves a constant part. So it counts as rounding (`shown`) if the sign changes
and the mean over the draws is within two standard errors of zero. How far each program's own value moves is
given too, and decides nothing."""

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
    elsewhere, paired = 0.0, []
    for _ in range(DRAWS):
        _, a, b, _ = both(np.nextafter(data, np.where(rng.integers(0, 2, len(data)) == 1, np.inf, -np.inf)))
        paired.append(float((a[at] - b[at]) / b[at]))
        for name, new, old in (("seis", a, ours), ("SourceSpec", b, theirs)):
            r = abs(new - old) / abs(old)
            moved[name].append(float(r[at]))
            elsewhere = max(elsewhere, float(np.nanmax(np.delete(r, at))))
    mean, scatter = float(np.mean(paired)), float(np.std(paired, ddof=1))
    error = scatter / np.sqrt(DRAWS)
    shown = min(paired) < 0 < max(paired) and abs(mean) <= 2 * error
    return dict(shown=bool(shown), draws=DRAWS, frequency=float(grid[at]), first_frequency_of_the_window=first_frequency, difference=difference,
                signed_difference=float((ours[at] - theirs[at]) / theirs[at]),
                difference_on_the_changed_records=dict(mean=mean, standard_deviation=scatter, standard_error=float(error), median=float(np.median(paired)),
                                                       negative=int(sum(x < 0 for x in paired)), beyond_the_tolerance=int(sum(abs(x) > 1e-9 for x in paired)),
                                                       each=paired),
                seis=float(ours[at]), sourcespec=float(theirs[at]), value_over_the_largest=float(ours[at] / np.nanmax(ours)),
                next_value_over_this=float(ours[at + 1] / ours[at]),
                largest_move={k: max(v) for k, v in moved.items()}, median_move={k: float(np.median(v)) for k, v in moved.items()},
                largest_move_at_the_other_frequencies=elsewhere,
                moves={k: sorted(v) for k, v in moved.items()})
