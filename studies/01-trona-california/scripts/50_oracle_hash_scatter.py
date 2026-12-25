# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Two results of scripts/44_oracle_hash.py that are beyond their limits, looked at closer. The limits and
the verdicts stay those of that script; this is evidence on the causes only.

1. Grades on the Hypoinverse locations. Four realizations of each program give a rough mean of how many
   grades differ. Here each has REALIZATIONS: seis (`hash.legacy`) with the seeds 0, 1, 2, ..., and the
   original with its events solved in as many cyclic orders, which moves its single random stream on from
   event to event. The first four of each are those of scripts/44_oracle_hash.py. If the two programs drew
   from the same distribution, the labels "seis" and "original" of the realizations could be exchanged:
   the excess of the pairs of both programs over the pairs of one is compared with that of random labels.
2. The azimuthal gap of one event on the GrowClust locations, computed from the azimuths in the original's
   input file by the steps of its GET_GAP, in single and in double precision.

Writes results/oracle_hash_scatter.json."""

import json
import os
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import pandas as pd
import seis.source.hash as hash
from common import OUT, comcat_id, hk_model, inventory, load_tables
from seis import core
from seis.test.reference.hash import focal_mechanisms as original
from seis.test.reference.hash.core import read_output

REALIZATIONS = 16
FIRST = 4  # those of scripts/44_oracle_hash.py
PERMUTATIONS = 9999
THREADS = int(os.environ.get("THREADS", 3))
KW = dict(max_azimuthal_gap=120.0, max_takeoff_gap=90.0)
inv, model = inventory(), hk_model()
catalog = load_tables("tables_hypo")
solved = set(pd.read_pickle(OUT / "hash_scsn_hypo.pkl").event_id)
step = len(solved) // FIRST  # the orders of scripts/44_oracle_hash.py, then those between them
SHIFTS = [k * step + j * (step // (REALIZATIONS // FIRST)) for j in range(REALIZATIONS // FIRST) for k in range(FIRST)]
assert len(set(SHIFTS)) == REALIZATIONS


def grades(result):
    fm = core.to_tables(result).focal_mechanisms
    fm = fm[fm.preferred]
    return pd.Series(fm.quality.to_numpy(), index=fm.event_id.to_numpy())


def shifted(shift):
    d = catalog.as_dict()
    ev = d["events"]
    pos = np.flatnonzero(ev.event_id.isin(solved).to_numpy())
    order = np.arange(len(ev))
    order[pos] = np.roll(pos, -shift)
    d["events"] = ev.iloc[order].reset_index(drop=True)
    return core.EventTables(**d)


def run(job):
    program, k = job
    if program == "seis":
        return grades(hash.legacy.focal_mechanisms(catalog, inv, model, **KW, n_trials=30, seed=k).catalog)
    return grades(original(shifted(SHIFTS[k]), inv, model, **{a: int(v) for a, v in KW.items()}, n_trials=30))


# --- 1. Grades ----------------------------------------------------------------------------------------------
warnings.simplefilter("ignore")
jobs = [(p, k) for k in range(REALIZATIONS) for p in ("seis", "original")]
with ThreadPoolExecutor(THREADS) as pool:
    done = dict(zip(jobs, pool.map(run, jobs)))
runs = [done["seis", k] for k in range(REALIZATIONS)] + [done["original", k] for k in range(REALIZATIONS)]
n = len(runs)
differ = np.zeros((n, n), int)
for i, j in combinations(range(n), 2):
    m = pd.concat([runs[i], runs[j]], axis=1, join="inner")
    differ[i, j] = differ[j, i] = int((m[0] != m[1]).sum())
is_seis = np.arange(n) < REALIZATIONS
upper = np.triu(np.ones((n, n), bool), 1)


def kinds(label):
    a, b = np.meshgrid(label, label, indexing="ij")
    return {"seis against the original": differ[upper & (a != b)], "original against original": differ[upper & ~a & ~b],
            "seis against seis": differ[upper & a & b]}


def excess(label):
    both, one, other = (v.mean() for v in kinds(label).values())
    return float(both - (one + other) / 2)


def spread(v):
    return dict(pairs=len(v), mean=float(v.mean()), standard_deviation=float(v.std(ddof=1)), lowest=int(v.min()),
                highest=int(v.max()), p10_p90=[float(x) for x in np.percentile(v, [10, 90])])


rng = np.random.default_rng(0)
mine, random_labels = excess(is_seis), [excess(rng.permutation(is_seis)) for _ in range(PERMUTATIONS)]
kept = json.loads((OUT / "oracle_hash.json").read_text())
first = [k for k in range(n) if k % REALIZATIONS < FIRST]
for expected, pairs in (
        ("of each two realizations of the original", [(i, j) for i, j in combinations(first, 2) if not is_seis[i] and not is_seis[j]]),
        ("of each of seis's with each of the original's", [(i, j) for i in first for j in first if is_seis[i] and not is_seis[j]])):
    assert sorted(differ[p] for p in pairs) == kept["monte_carlo"]["hash.legacy"]["hypoinverse"]["grade disagreements"][expected], expected
# how often four other realizations of the original would miss the limit of scripts/44_oracle_hash.py, which is the
# mean of the first realization against the next three, plus 2
own, misses = differ[REALIZATIONS:, REALIZATIONS:], []
for _ in range(PERMUTATIONS):
    p = rng.permutation(REALIZATIONS)
    a, b = p[:FIRST], p[FIRST:2 * FIRST]
    misses.append(own[a, b].mean() > own[a[0], a[1:]].mean() + 2)
report = dict(grades=dict(
    run="Hypoinverse locations, hash.legacy against HASH v1.2, 30 trials", realizations_of_each=REALIZATIONS,
    seis_seeds=list(range(REALIZATIONS)), original_event_shifts=SHIFTS, events_solved=sorted({len(r) for r in runs}),
    grades_that_differ={k: spread(v) for k, v in kinds(is_seis).items()},
    excess_of_seis_against_original=mine, permutations=PERMUTATIONS,
    share_of_random_labels_with_as_much=(1 + sum(x >= mine for x in random_labels)) / (PERMUTATIONS + 1),
    share_of_draws_in_which_the_original_misses_that_limit_against_itself=float(np.mean(misses))))
print(json.dumps(report, indent=1), flush=True)

# --- 2. The gap -----------------------------------------------------------------------------------------------
grow = load_tables("tables_grow")
gaps = []
for comcat, _, whole in kept["one_trial"]["hash.legacy"]["growclust"][
        "gaps that differ on the azimuths in the file: event, degrees, the original's"]:
    event = [e for e in grow.events.event_id if comcat_id(e) == comcat]
    with tempfile.TemporaryDirectory() as work:
        original(grow.select(event), inv, model, **{a: int(v) for a, v in KW.items()}, n_trials=1, workdir=work)
        head, *lines = (Path(work) / "hash.inp").read_text().splitlines()
        azimuths = [line.split()[0] for line in lines[:int(head.split()[1])]]
        mechs, _, rays = read_output(Path(work) / "hash.out")
    assert int(mechs[0].azimuthal_gap) == whole
    out = dict(event=comcat, printed_by_the_original=whole)
    for name, real in (("single", np.float32), ("double", np.float64)):
        # GET_GAP: rays that leave downwards are turned over, the azimuths sorted, and the largest step cut to whole degrees
        a = np.array([real(azimuths[i]) for i in rays.observation], real)
        down = (rays.takeoff_hash > 90).to_numpy()
        a[down] = a[down] - real(180)
        a[a < 0] += real(360)
        a = np.sort(a)
        steps = np.append(np.diff(a), a[0] - a[-1] + real(360))
        k = int(steps.argmax())
        out[name] = dict(gap=repr(float(steps[k])), whole_degrees=int(steps[k]), from_azimuth=repr(float(a[k])),
                         to_azimuth=repr(float(a[(k + 1) % len(a)])))
    gaps.append(out)
report["azimuthal_gaps"] = gaps
print(json.dumps(gaps, indent=1))
(OUT / "oracle_hash_scatter.json").write_text(json.dumps(report, indent=1) + "\n")
