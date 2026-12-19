# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the mechanisms: HASH v1.2 on the polarities, stations, model and settings seis received.

The oracle is hash_seis, the driver seis's scripts/build_reference.sh builds around HASH v1.2's
subroutines with seis's include files (SEIS_BIN_DIR), run as seis's oracle tests run it
(seis.test.reference.hash.focal_mechanisms), on the five runs of scripts/01_mechanisms.py: the
analyst polarities (control), the automatic ones and the automatic ones where the analysts decided
(restricted), with the default pick uncertainties and with pick_uncertainty=0.01.

The study ran seis with its default legacy_hash_v12=False, which fixes three bugs of HASH v1.2
(seis's PORTING.md for HASH, deviations 1 to 3: the misfit weights behind the grades, the truncated
largest rotation of MECH_PROB, the truncated gaps); legacy_hash_v12=True restores them, so seis is
also run that way, as the like-for-like comparison.

The comparisons:

1. seis as run: the copy of the study's step reproduces results/<run>.csv.
2. Thirty trials, as the study ran them: eight realizations of each side (the original's from one
   run of hash_seis on eight copies of the events, oracle_realizations(); seis's seeds 0 to 7),
   compared with the statistics and limits of seis's Monte-Carlo test diff_mc.rs; and each side's
   numbers against the SCSN catalog, as the study reports them.
3. One trial (nothing random but the random subsets of events with more than 500 acceptable
   mechanisms): seis's one-trial test limits (tests/oracle_tests/test_hash.py), and on the sampled
   events eight realizations of each side against the original's own spread.
4. The two default runs, whose 8 events are fewer than diff_mc.rs's 10: event by event, 256
   realizations of each side and a permutation test of whether seis's mechanisms are distributed
   as the original's; beside it, deciding nothing, the earlier comparison of 32 realizations, a
   second distance and diff_mc.rs's scatter rule per event.

The original's realizations: HASH has no seed, and both its random streams restart with every run of
hash_seis, so the realizations are one run on copies of the events, through which both run on. The
random subsets come from the compiler's rand(0), about 500 draws for an event that HASH samples, of a
period near 2^31: no realization reuses them. The depth perturbations come from RAN_NORM
(util_subs.f), twelve draws of a linear congruential generator of period 120,050 per normal draw,
n_trials - 1 normal draws for every event read. Within a set of realizations no event gets a draw
twice (places()), but that does not make its depths independent: the generator's draws 1,715 k apart
differ by a constant, modulo 120,050, so some realizations perturb the depths almost alike
(alike_depths()).
"""

from pathlib import Path
import dataclasses
import json
import os
import re
import warnings

import numpy as np
from obspy.imaging.beachball import aux_plane
import pandas as pd

import seis
import seis.io as sio
import seis.source.hash as hash
from seis import pick, source
from seis.core import velocity
from seis.core.tables import EventTables
from seis.source.hash._catalog import collect
from seis.test.reference.hash import focal_mechanisms as original
from seis.test.reference.hash.core import MAX_TABLE_DEPTH
import seis.test.reference.hash.core as reference_core

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/borrego-polarity"
REALIZATIONS = 8
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hash_seis): seis's scripts/build_reference.sh")
SETTINGS = dict(bad_fraction=0.05, max_distance=120000, max_takeoff_gap=90, max_azimuthal_gap=360, n_trials=30,
                grid_spacing=5, cutoff_angle=45, min_multiple_probability=0.1)
RUNS = ("control", "automatic", "automatic_after_warning", "restricted", "restricted_after_warning")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- 1. seis as run: the polarities and the five HASH runs of scripts/01_mechanisms.py ---------
t = sio.read_events(DATA / "events.xml")
inv = seis.read_inventory(DATA / "stations.xml")
st = seis.read(DATA / "waveforms.mseed")
p = t.picks.query("phase_hint=='P'").copy()
truth = p.polarity.copy()
p = p.drop(columns="polarity")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    measured = pick.polarity(st, p)
    probe = pick.polarity(st, p, pick_uncertainty=0.01)
for name, table in (("polarity", measured), ("polarity_after_warning", probe)):
    study = pd.read_csv(OUT / f"{name}.csv", keep_default_na=False, na_values=[""])
    assert (study.polarity.fillna("").to_numpy() == table.polarity.fillna("").to_numpy()).all(), name
    for k in ("p_up", "p_down"):
        assert np.allclose(study[k], table[k], rtol=0, atol=1e-15, equal_nan=True), (name, k)
known = truth.isin(["positive", "negative"])
labels = {"control": truth, "automatic": measured.polarity, "automatic_after_warning": probe.polarity,
          "restricted": measured.polarity.where(known, "undecidable"),
          "restricted_after_warning": probe.polarity.where(known, "undecidable")}
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(depth, vp, vp / 1.73)
ref = pd.read_csv(DATA / "selected_mechanisms.txt", sep=r"\s+", header=None, usecols=[6, 11, 12, 13])
ref.columns = ["event_id", "strike", "dip", "rake"]
ref["event_id"] = ref.event_id.astype(str)


def events(run):
    """The catalog of `run`: the analyst picks with the run's P polarities (every other table unchanged)."""
    picks = t.picks.copy()
    picks.loc[p.index, "polarity"] = labels[run]
    return EventTables(**{**t.as_dict(), "picks": picks})


def rows(result):
    """The preferred solutions of a catalog result, by SCSN event ID."""
    fm = result.focal_mechanisms
    fm = fm[fm.preferred]
    out = []
    for f in fm.itertuples():
        comment = str(f.comments)
        rms = re.search(r"fault plane uncertainty (\d+) deg", comment)
        aux = re.search(r"auxiliary plane uncertainty (\d+) deg", comment)
        n_acc = re.search(r"acceptable mechanisms (\d+)", comment)
        printed = re.search(r"probability ([0-9.]+);", comment)  # as seis's one-trial test reads it
        out.append(dict(event_id=f.event_id.split("=")[-1], grade=f.quality, n=f.station_polarity_count,
                        misfit=f.misfit, probability=f.probability, probability_printed=float(printed[1]),
                        strike=f.strike_1, dip=f.dip_1, rake=f.rake_1,
                        rms_angle=int(rms[1]) if rms else np.nan, aux_rms_angle=int(aux[1]) if aux else np.nan,
                        n_acceptable=int(n_acc[1]) if n_acc else np.nan, gap=f.azimuthal_gap))
    return pd.DataFrame(out, columns=["event_id", "grade", "n", "misfit", "probability", "probability_printed",
                                      "strike", "dip", "rake", "rms_angle", "aux_rms_angle", "n_acceptable", "gap"])


def seis_run(run, n_trials=30, seed=0, legacy=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rows(hash.focal_mechanisms(events(run), inv, model, **dict(SETTINGS, n_trials=n_trials), seed=seed,
                                          legacy_hash_v12=legacy))


def oracle_run(run, n_trials=30):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rows(original(events(run), inv, model, **dict(SETTINGS, n_trials=n_trials)))


def ran_norm(state=314159, a=2311, c=25367, m=120050):
    """One period of the uniform draws RAN_NORM sums (util_subs.f: jran = mod(jran*ia + ic, im))."""
    draws = [(state * a + c) % m]
    while (x := (draws[-1] * a + c) % m) != draws[0]:
        draws.append(x)
    return np.array(draws) / m


RAN_NORM = ran_norm()
RAN_NORM_PERIOD = len(RAN_NORM)


def places(n, kept, sizes, n_trials):
    """The place in a run of hash_seis at which each realization (row) reads each event of `kept`
    (column), for sets of realizations of the given sizes. Realization 0 is the run's n events, every
    other one a copy of `kept` alone. An event's depths take 12 (n_trials - 1) draws of RAN_NORM, and
    within a set no event gets a draw twice: a copy waits until that holds, for as few places as that
    takes (filled by an event HASH fails before it draws a subset)."""
    draws, sets, end = 12 * (n_trials - 1), [], n
    for size in sizes:
        rows_ = [] if sets else [np.array(kept)]
        while len(rows_) < size:
            new = end + np.arange(len(kept))
            gap = (new - np.array(rows_).reshape(-1, len(kept))) * draws % RAN_NORM_PERIOD
            end += 1
            if (np.minimum(gap, RAN_NORM_PERIOD - gap) >= draws).all():
                rows_.append(new)
                end = new[-1] + 1
            assert end < RAN_NORM_PERIOD, (sizes, n_trials)
        sets.append(rows_)
    return np.array([r for rows_ in sets for r in rows_])


def oracle_realizations(run, n_trials, sizes, keep=None):
    """The original's realizations of `run`, sum(sizes) of them in sets of the given sizes, each a table
    of preferred solutions as rows() gives them: one run of hash_seis, through the wrapper, on the
    run's events followed by copies of the events in `keep` (every event if None), at places(), so
    that neither random stream restarts. Every copy is read by the wrapper itself (its index mapped
    back to the event's), and copy 0, the ordinary run, is checked against a separate ordinary run."""
    plain = oracle_run(run, n_trials)
    run_, out = reference_core._run, []

    def repeated(inputs, *args, **kwargs):
        if not out:
            ids = [str(x).split("=")[-1] for x in inputs.events.event_id]
            later = [i for i, e in enumerate(ids) if keep is None or e in keep]
            assert keep is None or len(later) == len(keep), run
            at = places(len(ids), later, sizes, n_trials)
            copy = np.full(at.max() + 1, -1)  # -1: an event that only fills a place
            copy[:len(ids)], copy[at] = 0, np.arange(len(at))[:, None]
            order = np.full(len(copy), next((i for i in range(len(ids)) if i not in later), -1))
            order[:len(ids)], order[at] = np.arange(len(ids)), later
            assert (order >= 0).all(), (run, n_trials, sizes)  # no event HASH fails to fill a place with
            start, end = inputs.offsets[:-1], inputs.offsets[1:]
            many = dataclasses.replace(
                inputs, events=inputs.events.iloc[order].reset_index(drop=True),
                observations=pd.concat([inputs.observations.iloc[start[i]:end[i]] for i in order], ignore_index=True),
                offsets=np.r_[0, np.cumsum([end[i] - start[i] for i in order])])
            per_copy = [[] for _ in range(sum(sizes))]
            for m in run_(many, *args, **kwargs):
                if copy[m.index] >= 0:
                    per_copy[copy[m.index]].append(dataclasses.replace(m, index=int(order[m.index])))
            out.extend(per_copy)
        return out[len(reals)]

    reference_core._run, reals = repeated, []
    try:
        for _ in range(sum(sizes)):
            reals.append(oracle_run(run, n_trials))
    finally:
        reference_core._run = run_
    pd.testing.assert_frame_equal(plain, reals[0])  # copy 0 is the ordinary run
    return reals


def rotations(x, y):
    """Minimum rotation between the preferred mechanisms of x and y, by event."""
    m = x.merge(y, on="event_id", suffixes=("_x", "_y"))
    return pd.Series([source.kagan_angle(r.strike_x, r.dip_x, r.rake_x, r.strike_y, r.dip_y, r.rake_y)
                      for r in m.itertuples()], index=m.event_id, dtype=float)


as_run = {}
for run in RUNS:
    s = seis_run(run)
    study = pd.read_csv(OUT / f"{run}.csv", dtype={"id": str}).dropna(subset=["strike_1"])
    m = study.merge(s.add_prefix("seis_"), left_on="id", right_on="seis_event_id")
    assert len(m) == len(study) == len(s), run
    for a, b in (("strike_1", "strike"), ("dip_1", "dip"), ("rake_1", "rake"), ("misfit_seis", "misfit")):
        assert np.allclose(m[a], m["seis_" + b], rtol=0, atol=1e-9), (run, a)
    assert (m.quality_seis == m.seis_grade).all() and (m.station_polarity_count == m.seis_n).all(), run
    as_run[run] = s

# --- 2. Thirty trials: eight realizations of each side ------------------------------------------
# diff_mc.rs's statistics (seis's PORTING.md for HASH, "Differential tests and tolerances"): its median
# (the upper middle value), the uncertainty as the mean of the two planes' RMS angles, the standard
# error of the bias; each statistic per pair of realizations, averaged over the pairs. Adapted:
# the RMS angles are in whole degrees on both sides, as both catalogs record them (diff_mc.rs takes
# them unrounded), and diff_mc.rs's two realizations a side become eight (the bias's standard error
# from the spread of each side's realizations about its first). Events solved by one side only
# count as failure disagreements.
seis_reals = {run: [as_run[run]] + [seis_run(run, seed=k) for k in range(1, REALIZATIONS)] for run in RUNS}
legacy_reals = {run: [seis_run(run, seed=k, legacy=True) for k in range(REALIZATIONS)] for run in RUNS}
oracle_reals = {run: oracle_realizations(run, 30, [REALIZATIONS]) for run in RUNS}


def upper_median(v):
    v = np.sort(np.asarray(v, float))
    return float(v[min(int(len(v) * .5), len(v) - 1)])


def uncertainty(r):
    return (r.rms_angle + r.aux_rms_angle) / 2


def pair_stats(x, y):
    m = x.assign(var=uncertainty(x)).merge(y.assign(var=uncertainty(y)), on="event_id")
    rot = rotations(x, y)
    return dict(median=upper_median(rot), mean=float(rot.mean()), largest=float(rot.max()),
                probability=float((m.probability_x - m.probability_y).abs().mean()),
                uncertainty=float((m.var_x - m.var_y).abs().mean()), grades=int((m.grade_x != m.grade_y).sum()),
                failures=len(set(x.event_id) ^ set(y.event_id)))


def bias(s, o, k):
    """diff_mc.rs's bias test (as in study 03's oracle): seis's mean minus the oracle's over the
    realizations, averaged over the events both always solve, and its standard error
    sqrt((sd_o^2 + sd_r^2) / (2 R) / n)."""
    col = (lambda r: r.set_index("event_id").probability) if k == "probability" else (
        lambda r: uncertainty(r).set_axis(r.event_id))
    a = pd.concat([col(r) for r in s], axis=1, join="inner")
    b = pd.concat([col(r) for r in o], axis=1, join="inner")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d = a.mean(axis=1) - b.mean(axis=1)
    sd_o = np.std(np.concatenate([(b.iloc[:, j] - b.iloc[:, 0]).to_numpy() for j in range(1, b.shape[1])]), ddof=1)
    sd_r = np.std(np.concatenate([(a.iloc[:, j] - a.iloc[:, 0]).to_numpy() for j in range(1, a.shape[1])]), ddof=1)
    se = np.sqrt((sd_o ** 2 + sd_r ** 2) / (2 * a.shape[1]) / len(d))
    return float(d.mean()), float(se), len(d)


noise, mc_limits = [], {}


def monte_carlo(run, side, s, o):
    pairs = {"oracle-oracle": [(o[0], o[k]) for k in range(1, REALIZATIONS)],
             "seis-seis": [(s[0], s[k]) for k in range(1, REALIZATIONS)],
             "seis-oracle": [(s[k], o[k]) for k in range(REALIZATIONS)]}
    # the largest rotation over every pair of each kind (28, 28 and 64 pairs): not a diff_mc.rs limit
    every = {"oracle-oracle": [(o[i], o[j]) for i in range(REALIZATIONS) for j in range(i + 1, REALIZATIONS)],
             "seis-seis": [(s[i], s[j]) for i in range(REALIZATIONS) for j in range(i + 1, REALIZATIONS)],
             "seis-oracle": [(x, y) for x in s for y in o]}
    means = {}
    for kind, pp in pairs.items():
        stt = [pair_stats(x, y) for x, y in pp]
        means[kind] = {k: float(np.mean([x[k] for x in stt])) for k in stt[0] if k != "largest"}
        noise.append(dict(run=run, seis=side, pair=kind, pairs=len(pp), **{f"mean_{k}": v for k, v in means[kind].items()},
                          largest_rotation=max(x["largest"] for x in stt), all_pairs=len(every[kind]),
                          largest_rotation_all_pairs=max(float(rotations(x, y).max()) for x, y in every[kind])))
    so, oo = means["seis-oracle"], means["oracle-oracle"]
    limits = {f"{k} ({what})": (1.25 * oo[k] + add, so[k]) for k, what, add in (
        ("median", "median rotation, degrees", 1), ("mean", "mean rotation, degrees", 1),
        ("probability", "mean absolute probability difference", .01),
        ("uncertainty", "mean absolute difference of the planes' mean RMS angle, degrees", .5))}
    limits["grade disagreements"] = (oo["grades"] + 2, so["grades"])
    limits["failure disagreements"] = (oo["failures"] + 1, so["failures"])
    out = {k: dict(tolerance=tol, observed=v, met=bool(v <= tol)) for k, (tol, v) in limits.items()}
    for k in ("probability", "uncertainty"):
        b, se, n = bias(s, o, k)
        out[f"{k} bias"] = dict(tolerance=f"within 3 standard errors ({3 * se:.4f})", observed=b, events=n,
                                met=bool(abs(b) <= 3 * se))
    common = out["probability bias"]["events"]
    out["events"] = dict(tolerance="at least 10", observed=common, met=common >= 10,
                         reason="diff_mc.rs asserts at least 10 events solved in every realization before its "
                                "limits; with fewer, the limits are reported but decide nothing")
    out["all met"] = all(v["met"] for v in out.values() if isinstance(v, dict))
    mc_limits.setdefault(side, {})[run] = out


for run in RUNS:
    monte_carlo(run, "as run (legacy_hash_v12=False)", seis_reals[run], oracle_reals[run])
    monte_carlo(run, "legacy_hash_v12=True", legacy_reals[run], oracle_reals[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_noise.csv", index=False)

# The study's numbers from each side: solutions, rotation from SCSN, grades (first realization; and
# the spread of the median over the eight)
summary = []
for run in RUNS:
    for side, reals in (("seis, as run", seis_reals[run]), ("seis, legacy_hash_v12=True", legacy_reals[run]),
                        ("hash_seis", oracle_reals[run])):
        med = [rotations(ref, r).median() for r in reals]
        r0 = rotations(ref, reals[0])
        summary.append(dict(run=run, program=side, solutions=len(reals[0]), median_rotation_scsn=r0.median(),
                            within_35=int((r0 <= 35).sum()), polarities=int(reals[0].n.sum()),
                            **{f"grade_{g}": int(reals[0].grade.eq(g).sum()) for g in "ABCD"},
                            median_misfit=reals[0].misfit.median(),
                            median_rotation_scsn_lowest=min(med), median_rotation_scsn_highest=max(med),
                            solutions_lowest=min(len(r) for r in reals), solutions_highest=max(len(r) for r in reals)))
pd.DataFrame(summary).to_csv(OUT / "oracle_summary.csv", index=False)
pairs = []
for run in RUNS:
    s, lg, o = as_run[run], legacy_reals[run][0], oracle_reals[run][0]
    m = s.merge(o, on="event_id", suffixes=("", "_oracle"), how="outer")
    m["rotation"] = m.event_id.map(rotations(s, o))
    m["rotation_legacy"] = m.event_id.map(rotations(lg, o))
    m["rotation_scsn"] = m.event_id.map(rotations(ref, s))
    m["rotation_scsn_oracle"] = m.event_id.map(rotations(ref, o))
    m.insert(0, "run", run)
    pairs.append(m)
pd.concat(pairs, ignore_index=True).to_csv(OUT / "oracle_mechanisms.csv", index=False)

# --- 3. One trial: nothing random but the sampled subsets ---------------------------------------
def largest(values):
    """The largest value, None for no values (a run whose events are all sampled, or none)."""
    return float(values.max()) if len(values) else None


def at_most(values, limit):
    return bool(len(values) == 0 or values.max() <= limit)


def to_print(value):
    """A difference of two printed probabilities, without its floating-point noise (None stays None)."""
    return None if value is None else round(value, 2)


single, one_trial = [], {}
for run in RUNS:
    o = oracle_run(run, n_trials=1)
    for side, legacy in (("as run", False), ("legacy_hash_v12=True", True)):
        s = seis_run(run, n_trials=1, legacy=legacy)
        m = s.merge(o, on="event_id", suffixes=("", "_oracle"), how="outer", indicator=True)
        both = m[m._merge == "both"].copy()
        both["rotation"] = both.event_id.map(rotations(s, o))
        sampled = both.n_acceptable > 500  # seis's count; hash_seis prints at most 500
        rot, gp = both.rotation.to_numpy(), (both.probability - both.probability_oracle).abs().to_numpy()
        # test_hash.py compares the probabilities as printed, to 0.01 (pytest.approx with abs only)
        printed = (both.probability_printed - both.probability_printed_oracle).abs().to_numpy()
        unsampled = ~sampled.to_numpy()
        same = ((both.grade == both.grade_oracle) & (both.n == both.n_oracle)).to_numpy()
        # gaps: the original truncates them to whole degrees, seis as run does not (deviation 3)
        same_gap = (both.gap == both.gap_oracle) if legacy else (np.floor(both.gap) == both.gap_oracle)
        single.append(both.drop(columns="_merge").assign(run=run, seis=side, sampled=sampled))
        one_trial.setdefault(side, {})[run] = {
            "solved by both": dict(tolerance="all", observed=f"{len(both)} of {len(m)}", met=bool(len(both) == len(m))),
            "events solved by the original": dict(
                tolerance="at least 20", observed=len(o), met=len(o) >= 20,
                reason="test_hash.py asserts at least 20 before its limits; with fewer, they are reported but decide "
                       "nothing"),
            "median rotation, degrees": dict(tolerance="below 0.02", observed=float(np.median(rot)),
                                             met=bool(np.median(rot) < .02)),
            "events above 0.1 degree": dict(tolerance=5, observed=int((rot > .1).sum()), met=bool((rot > .1).sum() <= 5)),
            "events above 0.1 degree, not sampled": dict(tolerance=5, observed=int((rot[unsampled] > .1).sum()),
                                                         met=bool((rot[unsampled] > .1).sum() <= 5)),
            "events at 5 degrees or more": dict(tolerance=0, observed=int((rot >= 5).sum()),
                                                met=bool((rot >= 5).sum() == 0)),
            "largest probability difference as printed, sampled": dict(
                tolerance=.04, observed=to_print(largest(printed[~unsampled])), met=at_most(printed[~unsampled], .04)),
            "largest probability difference as printed, not sampled": dict(
                tolerance=.01, observed=to_print(largest(printed[unsampled])), met=at_most(printed[unsampled], .01)),
            "largest probability difference, sampled": dict(tolerance=None, observed=largest(gp[~unsampled]), met=None,
                                                            reason="unprinted; test_hash.py compares them as printed"),
            "largest probability difference, not sampled": dict(tolerance=None, observed=largest(gp[unsampled]),
                                                                met=None, reason="unprinted"),
            "same grades and polarity counts": dict(tolerance="all", observed=int(same.sum()), met=bool(same.all())),
            "same azimuthal gaps": dict(tolerance="all", observed=int(same_gap.sum()), met=bool(same_gap.all()),
                                        reason="as run, seis's gap rounded down: the original truncates (deviation 3)"),
            "largest misfit difference": dict(tolerance=None, observed=float((both.misfit - both.misfit_oracle).abs().max()),
                                              met=None, reason="no limit: seis's one-trial test compares grades"),
            "sampled events": len(both[sampled]), "largest rotation, not sampled": largest(rot[unsampled])}
pd.concat(single, ignore_index=True).to_csv(OUT / "oracle_single_trial.csv", index=False)

def identical_pairs(reals, ids):
    """Pairs of realizations (each pair once) and events of ids with the same solution in both."""
    sol = [r.set_index("event_id").reindex(sorted(ids))[["strike", "dip", "rake", "probability"]].to_numpy()
           for r in reals]
    return int(sum((sol[i] == sol[j]).all(axis=1).sum() for i in range(len(sol)) for j in range(i + 1, len(sol))))


# One trial, eight realizations of each side (seis with legacy_hash_v12=True): on the events HASH
# samples, nothing but the random subsets differs, so they are compared with the original's own
# spread, by diff_mc.rs's scatter rules (1.25 times the original against itself, plus 1 degree, 0.01).
single_noise, one_trial_sampled = [], {}
for run in RUNS:
    o = oracle_realizations(run, 1, [REALIZATIONS])
    sr = [seis_run(run, n_trials=1, seed=k, legacy=True) for k in range(REALIZATIONS)]
    sampled_ids = set(sr[0].event_id[sr[0].n_acceptable > 500])
    if not sampled_ids:
        continue

    def sampled_stats(x, y):
        rot = rotations(x, y)
        rot = rot[rot.index.isin(sampled_ids)]
        m = x.merge(y, on="event_id")
        m = m[m.event_id.isin(sampled_ids)]
        return dict(median=float(rot.median()), mean=float(rot.mean()), largest=float(rot.max()),
                    probability=float((m.probability_x - m.probability_y).abs().mean()))

    means = {}
    for kind, pp in (("oracle-oracle", [(o[0], o[k]) for k in range(1, REALIZATIONS)]),
                     ("seis-oracle", [(sr[k], o[k]) for k in range(REALIZATIONS)])):
        st = [sampled_stats(x, y) for x, y in pp]
        means[kind] = {k: float(np.mean([x[k] for x in st])) for k in ("median", "mean", "probability")}
        means[kind]["largest"] = float(max(x["largest"] for x in st))
        single_noise.append(dict(run=run, pair=kind, pairs=len(pp), sampled_events=len(sampled_ids), **means[kind]))
    so, oo = means["seis-oracle"], means["oracle-oracle"]
    one_trial_sampled[run] = {
        "sampled events": len(sampled_ids),
        "the original's realizations identical on a sampled event": identical_pairs(o, sampled_ids),
        **{f"{k} ({what})": dict(tolerance=1.25 * oo[k] + add, observed=so[k], met=bool(so[k] <= 1.25 * oo[k] + add))
           for k, what, add in (("median", "mean of the median rotations, degrees", 1),
                                ("mean", "mean of the mean rotations, degrees", 1),
                                ("probability", "mean absolute probability difference", .01))},
        "largest rotation, seis against the original": so["largest"],
        "largest rotation, the original against itself": oo["largest"],
        "events": dict(tolerance="at least 10", observed=len(sampled_ids), met=len(sampled_ids) >= 10,
                       reason="as diff_mc.rs asks of its events; with fewer, the limits are reported but decide "
                              "nothing")}
pd.DataFrame(single_noise).to_csv(OUT / "oracle_single_trial_noise.csv", index=False)


# --- 4. The default runs, event by event ------------------------------------------------------
# The two default runs solve 8 events, fewer than the 10 diff_mc.rs asks for. So, per event: are
# seis's mechanisms distributed as the original's? A permutation test of the per-event energy
# statistic 2 mean(seis-original) - mean(seis-seis) - mean(original-original) of the rotation angles
# between mechanisms, over pairs of distinct realizations (an unbiased estimate, which can be
# negative), summed over the events, against 99,999 relabellings of the runs (whole runs, the same
# for every event).
#
# What decides: 256 realizations of each side, 30 trials, legacy_hash_v12=True (deviations 1 to 3
# restored). seis differs from the original if p < 0.01, the only rule of this test's first version.
# The sizes, the seeds and the rule were committed before this comparison ran, and it ran once.
# seis's realizations are its seeds 10000 to 10255, which no comparison had used; the original's are
# copies 32 to 287 of the 8 events that have at least min_observations (8) observations, in the run of
# hash_seis whose copies 0 to 31 are the earlier comparison's. The other 29 events have at most 7, so
# HASH fails them before it draws any subset, in every realization.
#
# Reported beside it, deciding nothing: seis as run, and one trial; the same test on the Euclidean
# distance of the unit moment tensors (whose population energy distance is zero only for equal
# distributions of the mechanisms, which rotation angles do not guarantee); per event, p-values
# adjusted by Holm's method, and diff_mc.rs's scatter limit for the median over 20 to 30 events,
# adapted to single events: the median rotation seis-original at most 1.25 times the original's own
# plus 1 degree; and the earlier comparison of 32 realizations (seis's seeds 0 to 31).
#
# That the original's realizations are independent rests on rand(0)'s subsets, which no realization
# reuses and which carry nearly all of the scatter (with one trial nothing else is random, and the
# mechanisms scatter about as much). The depths are not independent at every lag (alike_depths()).
#
# The history: the first version took the original's 32 realizations from runs with the events shifted
# cyclically. Every run restarts both streams, and the 32 shifts begin with only 8 different sampled
# events, so groups of realizations shared subset draws; that makes the original look too much like
# itself and the test reject too often (its p = 0.0001 was not valid). The second took 32 copies of
# all 37 events. They overran RAN_NORM's period, but the stretches that overlap belong to different
# events and the test compares each event with itself, so that does not explain its p = 0.0089. The
# third is the earlier comparison. All three used seis's seeds 0 to 31 and 32 realizations. The tensor
# test was added after the first version rejected, the scatter limit after the second.
EARLIER, LARGER = range(32), range(10000, 10256)  # seis's seeds; as many realizations of the original
PERMUTATIONS, ALPHA = 99999, 0.01


def rotation_matrix(reals, ids):
    """Per event of ids, the rotation (degrees) between every two of the realizations."""
    sol = np.stack([r.set_index("event_id").loc[ids, ["strike", "dip", "rake"]].to_numpy() for r in reals], axis=1)
    i, j = np.triu_indices(len(reals), 1)
    out = np.zeros((len(ids), len(reals), len(reals)))
    out[:, i, j] = out[:, j, i] = [source.kagan_angle(*x[i].T, *x[j].T) for x in sol]
    return out


def alike_depths(at, n_trials):
    """Per event (column of at, places()) and pair of its realizations, whether RAN_NORM perturbs their
    trial depths almost alike: a correlation above 0.8 of the two runs of normal draws, shifted by up
    to 9 trials (HASH pools an event's trials, so their order does not matter)."""
    n = n_trials - 1
    draws = (np.asarray(at).T[:, :, None] * 12 * n + np.arange(12 * n)) % RAN_NORM_PERIOD
    normals = RAN_NORM[draws].reshape(*draws.shape[:2], n, 12).sum(axis=-1) - 6
    out = np.zeros((len(normals), normals.shape[1], normals.shape[1]), bool)
    for k, x in enumerate(normals):
        for shift in range(10):
            a, b = ((y - y.mean(axis=1, keepdims=True)) / y.std(axis=1, keepdims=True)
                    for y in (x[:, shift:], x[:, :n - shift]))
            r = a @ b.T / (n - shift) > .8
            out[k] |= r | r.T
    return out


def tensors(strike, dip, rake):
    """Moment tensors of unit moment (north, east, down; Aki & Richards), as 6-vectors whose Euclidean
    distance is the tensors' Frobenius distance."""
    s, d, r = np.radians(strike), np.radians(dip), np.radians(rake)
    mxx = -(np.sin(d) * np.cos(r) * np.sin(2 * s) + np.sin(2 * d) * np.sin(r) * np.sin(s) ** 2)
    myy = np.sin(d) * np.cos(r) * np.sin(2 * s) - np.sin(2 * d) * np.sin(r) * np.cos(s) ** 2
    mzz = np.sin(2 * d) * np.sin(r)
    mxy = np.sin(d) * np.cos(r) * np.cos(2 * s) + 0.5 * np.sin(2 * d) * np.sin(r) * np.sin(2 * s)
    mxz = -(np.cos(d) * np.cos(r) * np.cos(s) + np.cos(2 * d) * np.sin(r) * np.sin(s))
    myz = -(np.cos(d) * np.cos(r) * np.sin(s) - np.cos(2 * d) * np.sin(r) * np.cos(s))
    return np.stack([mxx, myy, mzz, *(np.sqrt(2) * np.array([mxy, mxz, myz]))], axis=-1)


def tensor_distances(reals, ids):
    """Per event of ids, the Frobenius distance between the moment tensors of every two realizations."""
    m = np.stack([tensors(*r.set_index("event_id").loc[ids, ["strike", "dip", "rake"]].to_numpy().T)
                  for r in reals], axis=1)
    return np.linalg.norm(m[:, :, None, :] - m[:, None, :, :], axis=-1)


def energy(d, first):
    """Per event, the energy distance 2 mean(first-other) - mean(first-first) - mean(other-other) over
    the pairs of realizations (none with itself), first a mask of the realizations of one side."""
    a, b = first, ~first
    ia, ib = np.triu_indices(a.sum(), 1), np.triu_indices(b.sum(), 1)
    cross = d[:, a][:, :, b].mean(axis=(1, 2))
    return 2 * cross - d[:, a][:, :, a][:, ia[0], ia[1]].mean(axis=1) - d[:, b][:, :, b][:, ib[0], ib[1]].mean(axis=1)


def energies(d, masks):
    """energy() for every row of masks at once (d symmetric with a zero diagonal): per mask and event."""
    a = masks.astype(float)
    b = 1 - a
    na, nb = a.sum(axis=1), b.sum(axis=1)
    out = np.empty((len(masks), len(d)))
    for k, dk in enumerate(d):
        xa, xb = a @ dk, b @ dk
        out[:, k] = (2 * (xa * b).sum(axis=1) / (na * nb) - (xa * a).sum(axis=1) / (na * (na - 1))
                     - (xb * b).sum(axis=1) / (nb * (nb - 1)))
    return out


def holm(p):
    """Holm's step-down adjustment of the p-values p."""
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out


# the tensors: unit moment, traceless, and the same for a mechanism and its auxiliary plane
check = pd.concat(oracle_reals["control"], ignore_index=True)
mt = tensors(check.strike.to_numpy(), check.dip.to_numpy(), check.rake.to_numpy())
aux = np.array([aux_plane(*x) for x in check[["strike", "dip", "rake"]].to_numpy()])
assert np.allclose(np.linalg.norm(mt, axis=1), np.sqrt(2)) and np.allclose(mt[:, :3].sum(axis=1), 0)
assert np.allclose(mt, tensors(*aux.T), atol=1e-9)

MIN_OBSERVATIONS = reference_core.DEFAULTS.value("min_observations", None)


def compare(mine, theirs, at, n_trials):
    """The comparison of seis's realizations `mine` with the original's `theirs`, as many of each,
    read at the places `at`: its entry of oracle_tolerances.json and its rows per event."""
    both, size = sorted(mine[0].event_id), len(mine)
    # every realization of both sides solves the same events: none drops out of the comparison
    assert len(theirs) == size and all(sorted(r.event_id) == both for r in mine + theirs)
    rot = rotation_matrix(mine + theirs, both)
    first = np.r_[np.ones(size, bool), np.zeros(size, bool)]
    rng = np.random.default_rng(2026)
    masks = np.array([rng.permutation(first) for _ in range(PERMUTATIONS)])
    p_value = {}
    for name, dist in (("rotation angles", rot), ("moment tensors", tensor_distances(mine + theirs, both))):
        assert np.array_equal(np.diagonal(dist, axis1=1, axis2=2), np.zeros((len(both), 2 * size)))
        observed = energy(dist, first)
        relabelled = np.concatenate([energies(dist, m) for m in np.array_split(masks, 20)])
        assert np.allclose(energies(dist, first[None])[0], observed, rtol=0, atol=1e-9)
        assert np.allclose(relabelled[:3], [energy(dist, x) for x in masks[:3]], rtol=0, atol=1e-9)
        tie = 1e-9 * max(1.0, float(np.abs(observed).sum()))
        p_value[name] = (1 + int((relabelled.sum(axis=1) >= observed.sum() - tie).sum())) / (PERMUTATIONS + 1)
        if name == "rotation angles":
            p_each = (1 + (relabelled >= observed - 1e-9).sum(axis=0)) / (PERMUTATIONS + 1)
            energy_each = observed
    p_holm = holm(p_each)
    iu = np.triu_indices(size, 1)
    per_event, within = [], []
    for k, e in enumerate(both):
        oo, ss, so = rot[k, size:, size:][iu], rot[k, :size, :size][iu], rot[k, :size, size:]
        limit = 1.25 * float(np.median(oo)) + 1
        within.append(bool(np.median(so) <= limit))
        per_event.append(dict(event_id=e, median_seis_oracle=float(np.median(so)),
                              median_oracle_oracle=float(np.median(oo)), median_seis_seis=float(np.median(ss)),
                              scatter_limit=limit, within_scatter_limit=within[-1],
                              oracle_oracle_90th_percentile=float(np.percentile(oo, 90)),
                              energy=float(energy_each[k]), p=float(p_each[k]), p_holm=float(p_holm[k])))

    def test(name, **decides):
        p = p_value[name]
        return dict(**decides, observed=p, monte_carlo_standard_error=float(np.sqrt(p * (1 - p) / PERMUTATIONS)))

    p = p_value["rotation angles"]
    entry = dict(
        events=len(both), realizations=size, identical_original_pairs=identical_pairs(theirs, both),
        outcome="differs" if p < ALPHA else "no difference found",
        test=test("rotation angles", tolerance=f"p >= {ALPHA}", met=bool(p >= ALPHA)),
        test_with_moment_tensors=test("moment tensors"),
        events_within_scatter_limit=f"{sum(within)} of {len(within)}",
        events_below_alpha_holm=int((p_holm < ALPHA).sum()), events_below_alpha_unadjusted=int((p_each < ALPHA).sum()))
    if n_trials > 1:  # else no depth is perturbed
        # the original's own mean rotation, averaged over the events, with and without the pairs of alike depths
        alike, oo = alike_depths(at, n_trials)[:, iu[0], iu[1]], rot[:, size:, size:][:, iu[0], iu[1]]
        entry["pairs_with_alike_depths"] = dict(
            pairs=int(alike.sum()), of=alike.size,
            mean_rotation_minus_the_other_pairs=float(np.mean(
                [x[a].mean() - x[~a].mean() for x, a in zip(oo, alike) if a.any()])),
            mean_rotation=float(oo.mean()), mean_rotation_without_them=float(np.mean(
                [x[~a].mean() for x, a in zip(oo, alike)])))
    return entry, per_event


def written_inputs(run):
    """What the wrapper writes to hash.inp for `run`, every event of the catalog, the event IDs and the
    numbers of the events with at least min_observations observations."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = collect(events(run), inv, True, sp_ratios=None, takeoff_uncertainty=0.0,
                         bottom=float(model["depth"].values[0]) + MAX_TABLE_DEPTH)
    assert len(inputs.events) == len(t.events) == 37 and not inputs.skipped, run
    return (inputs, [str(e).split("=")[-1] for e in inputs.events.event_id],
            [i for i, n in enumerate(np.diff(inputs.offsets)) if n >= MIN_OBSERVATIONS])


# The two default runs give both programs the same inputs for the 8 events, so they are compared once.
written, ids, kept = written_inputs("automatic")
other, other_ids, other_kept = written_inputs("restricted")
assert (ids, kept) == (other_ids, other_kept)
pd.testing.assert_frame_equal(written.events, other.events)
for i in kept:
    pd.testing.assert_frame_equal(*(w.observations.iloc[w.offsets[i]:w.offsets[i + 1]].reset_index(drop=True)
                                    for w in (written, other)))
pd.testing.assert_frame_equal(as_run["automatic"], as_run["restricted"])
pd.testing.assert_frame_equal(oracle_reals["automatic"][0], oracle_reals["restricted"][0])

keep, sizes = {ids[i] for i in kept}, [len(EARLIER), len(LARGER)]
theirs = {n: oracle_realizations("automatic", n, sizes, keep) for n in (30, 1)}
pd.testing.assert_frame_equal(theirs[30][0], oracle_reals["automatic"][0])
default_runs, earlier_runs, default_rows = {}, {}, []
for mode, n_trials, legacy in (("30 trials, legacy_hash_v12=True", 30, True), ("30 trials, as run", 30, False),
                               ("one trial, legacy_hash_v12=True", 1, True)):
    at = places(len(ids), kept, sizes, n_trials)[:, np.argsort([ids[i] for i in kept])]  # sorted as compare() does
    for seeds, part, into in ((LARGER, slice(len(EARLIER), None), default_runs),
                              (EARLIER, slice(len(EARLIER)), earlier_runs)):
        mine = [seis_run("automatic", n_trials=n_trials, seed=k, legacy=legacy) for k in seeds]
        assert set(mine[0].event_id) == keep, mode
        into[mode], per_event = compare(mine, theirs[n_trials][part], at[part], n_trials)
        default_rows += [dict(mode=mode, realizations=len(seeds), **x) for x in per_event]
pd.DataFrame(default_rows).to_csv(OUT / "oracle_default_runs.csv", index=False)
save("oracle_tolerances", {
    "source": "seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis bbe14a0): the one-trial "
              "limits of tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    "oracle": "hash_seis (SEIS_BIN_DIR: seis's scripts/build_reference.sh at bbe14a0, -O3, without the per-file "
              "flags seis PR #47 added later; REPRODUCE.md compares its output with a build that has them), as "
              "seis.test.reference.hash.focal_mechanisms runs it",
    "monte_carlo": mc_limits, "one_trial": one_trial,
    "one_trial_sampled": dict(
        note="one trial, eight realizations of each side (seis with legacy_hash_v12=True), the events with more "
             "than 500 acceptable mechanisms, which HASH samples at random; diff_mc.rs's scatter rules",
        runs=one_trial_sampled),
    "realizations": dict(
        count=REALIZATIONS, seis_seeds=list(range(REALIZATIONS)),
        oracle="one run of hash_seis on the run's events written eight times in a row: both random streams run on, "
               f"none restarts, and no draw of RAN_NORM (period {RAN_NORM_PERIOD:,} draws) is used twice"),
    "default_runs_per_event": dict(
        note="the two default runs, which give the 8 events they solve the same inputs, event by event, 256 "
             "realizations of each side (seis: seeds 10000 to 10255; the original: copies 32 to 287 of the 8 events "
             "with at least 8 observations, in one hash_seis run); deciding: the test on the rotation angles between mechanisms, 30 trials, legacy_hash_v12=True, "
             "differs if p < 0.01; 99,999 relabellings of whole runs; sizes, seeds and rule committed before the "
             "run; reported beside it, deciding nothing: the same test on the Euclidean distances of the unit "
             "moment tensors, diff_mc.rs's scatter limit adapted to single events, per-event p-values (rotation "
             "angles, adjusted by Holm's method), the other modes, and the pairs of the original's realizations "
             "whose trial depths RAN_NORM perturbs almost alike (correlation above 0.8)",
        modes=default_runs,
        earlier=dict(note="the comparison before it: 32 realizations of each side (seis: seeds 0 to 31; the "
                          "original: copies 0 to 31 of the same run)", modes=earlier_runs))})
