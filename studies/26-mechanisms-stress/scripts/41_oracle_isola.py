# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the moment tensors: ISOLA-BaBoo 2024 (isola_nocova, built by seis's
scripts/build_reference.sh) on the 20 largest events of the first draw, given the records and Green's
functions that `moment_tensors` hands to its own inversion.

ISOLA takes at most 51 trial sources and 100 time shifts, so it searches the whole grid in parts: at
each of the places around the epicentre, all depths, in two halves of the time shifts. Its
correlations for all trial sources and shifts are compared with those of seis with
legacy mode: like ISOLA, it does not correct for the waves that a time shift pushes out of the
window. ISOLA writes them with four decimals. The Fortran programs state no errors.

Writes results/oracle_isola.csv, oracle_isola_largest.csv (the correlations that are farthest apart)
and the parts `isola_*` of oracle_tolerances.json. PROCESSES says how many runs of ISOLA go at once (6).
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # of each run of ISOLA, as PROCESSES of them go at once; read when numpy is imported
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import truth  # noqa: E402
import user  # noqa: E402
from oracles import DRAW, study_mechanisms, tolerances, write  # noqa: E402
from seis.source.isola import core as isola_core  # noqa: E402
from seis.test.reference import isola as original_isola  # noqa: E402

LIMIT = 1e-4  # of the scalar moment, and of a correlation
LAYERS = len(user.TENSOR_OPTIONS["trial_depths"])
ELEMENTS = ["m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"]
events, located = truth.events(DRAW), truth.located(DRAW, truth.events(DRAW))
large = events.mw.notna()
records = np.load(Path(__file__).resolve().parents[1] / "data" / f"records-{DRAW}.npz")["records"]
calls, binding = [], isola_core._isola


class Keep:
    """seis's compiled ISOLA, which keeps what `moment_tensors` hands to it."""

    def __getattr__(self, name):
        return getattr(binding, name)

    def moment_tensors(self, data, elementary, weights, frequency_min, frequency_max, rate, **options):
        given = options | dict(weights=weights, frequency_min=frequency_min, frequency_max=frequency_max, sampling_rate=rate)
        out = binding.moment_tensors(data, elementary, weights, frequency_min, frequency_max, rate, **options)
        calls.append((data, elementary, given, out))
        return out


isola_core._isola = Keep()
try:
    ours = user.tensors(located[large], records, events.time[large], user.store(), **user.TENSOR_WAYS["tensor"])
finally:
    isola_core._isola = binding
mine = study_mechanisms("tensors").query("way == 'tensor'").reset_index(drop=True)
pd.testing.assert_frame_equal(ours, mine[ours.columns], check_dtype=False)  # the study's results


def search(event, data, elementary, options, out):
    """ISOLA on the whole grid of one event: its answer, and every correlation beside seis's."""
    rate, reach = options["sampling_rate"], round(-out["shifts"][0] * options["sampling_rate"])
    assert (out["shifts"][0], out["shifts"][-1]) == (-reach / rate, reach / rate) and options["n_points"] % LAYERS == 0
    rest = {k: v for k, v in options.items() if k not in ("weights", "frequency_min", "frequency_max", "sampling_rate")} | dict(legacy_isola=True)
    legacy = binding.moment_tensors(data, elementary, options["weights"], options["frequency_min"], options["frequency_max"], rate, **rest)["correlation"]

    def part(place, low, high):
        first = place * LAYERS
        green = np.concatenate([elementary(i, i + 1) for i in range(first, first + LAYERS)])
        theirs = original_isola.invert(data, green, dt=1 / rate, freqmin=options["frequency_min"], freqmax=options["frequency_max"], weights=options["weights"],
                                       shift_first=low, shift_last=high, timeout=3600)
        corr, answer = theirs["corr"], theirs["inv3"].iloc[0]
        source, k = first + corr.point.to_numpy() - 1, np.round(corr.time_shift.to_numpy() * rate).astype(int) + reach
        best = theirs["inv1"].set_index("point").loc[answer.point].correlation
        return (best, first + int(answer.point) - 1, int(answer["shift"]) + reach, answer[ELEMENTS].to_numpy(float)), pd.DataFrame(
            dict(event=event, source=source, shift=corr.time_shift.to_numpy(), seis=legacy[source, k], isola=corr.correlation.to_numpy()))

    parts = [(p, low, high) for p in range(options["n_points"] // LAYERS) for low, high in ((-reach, 0), (1, reach))]
    with ThreadPoolExecutor(int(os.environ.get("PROCESSES", 6))) as pool:
        answers, pairs = zip(*pool.map(lambda a: part(*a), parts))
    return max(answers, key=lambda a: a[0]), pd.concat(pairs, ignore_index=True)


rows, largest = [], []
for event, call in zip(ours.event, calls):
    out = call[3]
    best, shift = out["best_point"], out["best_shift"]
    (_, source, at, tensor), pairs = search(event, *call)
    m0 = np.sqrt((tensor[:3] ** 2).sum() / 2 + (tensor[3:] ** 2).sum())
    pairs["apart"] = (pairs.seis - pairs.isola).abs()  # not a number: seis gives no solution, as most of the waves left the window
    alike = (pairs.seis.round(4) - pairs.isola).abs()
    rows.append(dict(event=event, places=call[2]["n_points"] // LAYERS, same_source=source == best, same_shift=at == shift,
                     tensor_apart=np.abs(tensor - out["tensor"][source, at]).max() / m0, pairs=len(pairs), without_solution=int(pairs.seis.isna().sum()),
                     beyond_the_limit=int((pairs.apart > LIMIT).sum()), correlation_apart=pairs.apart.max(), rounded_the_same=int((alike < 5e-5).sum()), rounded_apart=alike.max()))
    largest.append(pairs.nlargest(3, "apart").assign(place=lambda t: t.source // LAYERS, depth=lambda t: user.TENSOR_OPTIONS["trial_depths"][t.source % LAYERS]))
    print(rows[-1], flush=True)
table = pd.DataFrame(rows)
write(table, "oracle_isola")
largest = pd.concat(largest).nlargest(10, "apart")[["event", "source", "place", "depth", "shift", "seis", "isola", "apart"]]
largest.to_csv(Path(__file__).resolve().parents[1] / "results" / "oracle_isola_largest.csv", index=False, float_format="%.8g")
print(largest.to_string(index=False))
why = {"tensor": "of the scalar moment; ISOLA filters in single precision (seis's oracle test)", "correlation": "ISOLA writes four decimals (seis's oracle test)"}
tolerances({f"isola_{k}": dict(allowed=LIMIT, why=w, seen=float(f"{table[f'{k}_apart'].max():.4g}"), within=bool(table[f"{k}_apart"].max() <= LIMIT)) for k, w in why.items()})
