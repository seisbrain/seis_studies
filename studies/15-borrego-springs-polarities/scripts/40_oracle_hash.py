# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the mechanisms: HASH v1.2 on the polarities, stations, model and settings seis received.

The oracle is hash_seis, the driver seis's scripts/build_reference.sh builds around HASH v1.2's
subroutines with seis's include files (SEIS_BIN_DIR), run as seis's oracle tests run it
(seis.test.reference.hash.focal_mechanisms), on the five runs of scripts/01_mechanisms.py: the
network's polarities (control), seis's automatic ones and those of them where the network decided
(restricted), with seis's default (0.01 s, or a sample) and with the picks' own uncertainties.

The study ran seis.source.hash.focal_mechanisms, which fixes three bugs of HASH v1.2 (seis's
PORTING.md for HASH, deviations 1 to 3: the misfit weights behind the grades, the truncated largest
rotation of MECH_PROB, the truncated gaps); seis.source.hash.legacy.focal_mechanisms restores them,
so seis is also run that way, as the like-for-like comparison.

The comparisons:

1. seis as run: the copy of the study's step reproduces results/<run>.csv.
2. Thirty trials, as the study ran them: eight realizations of each side (the original's from one
   run of hash_seis on eight copies of the events, oracle_realizations(); seis's seeds 0 to 7),
   compared with the statistics and limits of seis's Monte-Carlo test diff_mc.rs; and each side's
   numbers against the SCSN catalog, as the study reports them.
3. One trial (nothing random but the random subsets of events with more than 500 acceptable
   mechanisms): seis's one-trial test limits (tests/oracle_tests/test_hash.py), and on the sampled
   events eight realizations of each side against the original's own spread.

The original's realizations: HASH has no seed, and both its random streams restart with every run of
hash_seis, so the realizations are one run on the events written eight times in a row, through which
both run on. The random subsets come from the compiler's rand(0), about 500 draws for an event that
HASH samples, of a period near 2^31. The depth perturbations come from RAN_NORM (util_subs.f), twelve
draws of a linear congruential generator of period 120,050 per normal draw, n_trials - 1 normal draws
for every event read: no draw of either is used twice.
"""

from pathlib import Path
import dataclasses
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

import seis
import seis.io as sio
import seis.source.hash as hash
from seis import pick, source
from seis.test.reference.hash import focal_mechanisms as original
import seis.test.reference.hash.core as reference_core

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/borrego-polarity"
REALIZATIONS = 8
RAN_NORM_PERIOD = 120050  # draws
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hash_seis): seis's scripts/build_reference.sh")
SETTINGS = dict(bad_fraction=0.05, max_station_distance=120000, max_takeoff_gap=90, max_azimuthal_gap=360, n_trials=30,
                settings=dict(dang=5, cangle=45, prob_max=0.1))
RUNS = ("control", "automatic", "automatic_own_uncertainty", "restricted", "restricted_own_uncertainty")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- 1. seis as run: the polarities and the five HASH runs of scripts/01_mechanisms.py ---------
t = sio.read_events(DATA / "events.xml")
inv = seis.read_inventory(DATA / "stations.xml")
spool = seis.spool(DATA / "waveforms.mseed")
p = t.picks.query("phase_hint=='P'").copy()
truth = p.polarity.copy()
p = p.drop(columns="polarity")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    default = pick.polarity(spool, p)
    own = pick.polarity(spool, p, pick_uncertainty="own")
for name, table in (("polarity", default), ("polarity_own_uncertainty", own)):
    study = pd.read_csv(OUT / f"{name}.csv", keep_default_na=False, na_values=[""])
    assert (study.polarity.fillna("").to_numpy() == table.polarity.fillna("").to_numpy()).all(), name
    for k in ("p_up", "p_down"):
        assert np.allclose(study[k], table[k], rtol=0, atol=1e-15, equal_nan=True), (name, k)
known = truth.isin(["positive", "negative"])
labels = {"control": truth, "automatic": default.polarity, "automatic_own_uncertainty": own.polarity,
          "restricted": default.polarity.where(known, "undecidable"),
          "restricted_own_uncertainty": own.polarity.where(known, "undecidable")}
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=depth, vp=vp, vs=vp / 1.73)
ref = pd.read_csv(DATA / "selected_mechanisms.txt", sep=r"\s+", header=None, usecols=[6, 11, 12, 13])
ref.columns = ["event_id", "strike", "dip", "rake"]
ref["event_id"] = ref.event_id.astype(str)


def events(run):
    """The catalog of `run`: the network's picks with the run's P polarities (every other table unchanged)."""
    picks = t.picks.copy()
    picks.loc[p.index, "polarity"] = labels[run]
    return t.replace(picks=picks)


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
        program = hash.legacy if legacy else hash
        return rows(program.focal_mechanisms(events(run), inv, model, **dict(SETTINGS, n_trials=n_trials),
                                             seed=seed).catalog)


def oracle_run(run, n_trials=30):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rows(original(events(run), inv, model, **dict(SETTINGS, n_trials=n_trials)))


def oracle_realizations(run, n_trials=30):
    """The original's realizations of `run`, each a table of preferred solutions as rows() gives them:
    one run of hash_seis, through the wrapper, on the run's events written REALIZATIONS times in a
    row, so that neither random stream restarts. Every copy is read by the wrapper itself (its index
    mapped back to the event's), and the first is checked against a separate ordinary run."""
    plain = oracle_run(run, n_trials)
    run_, out = reference_core._run, []

    def repeated(inputs, *args, **kwargs):
        if not out:
            n = len(inputs.events)
            assert 12 * (n_trials - 1) * n * REALIZATIONS < RAN_NORM_PERIOD
            order = np.tile(np.arange(n), REALIZATIONS)
            start, end = inputs.offsets[:-1], inputs.offsets[1:]
            many = dataclasses.replace(
                inputs, events=inputs.events.iloc[order].reset_index(drop=True),
                observations=pd.concat([inputs.observations.iloc[start[i]:end[i]] for i in order], ignore_index=True),
                offsets=np.r_[0, np.cumsum([end[i] - start[i] for i in order])])
            per_copy = [[] for _ in range(REALIZATIONS)]
            for m in run_(many, *args, **kwargs):
                per_copy[m.index // n].append(dataclasses.replace(m, index=m.index % n))
            out.extend(per_copy)
        return out[len(reals)]

    reference_core._run, reals = repeated, []
    try:
        for _ in range(REALIZATIONS):
            reals.append(oracle_run(run, n_trials))
    finally:
        reference_core._run = run_
    pd.testing.assert_frame_equal(plain, reals[0])  # the first copy is the ordinary run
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
oracle_reals = {run: oracle_realizations(run) for run in RUNS}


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
    monte_carlo(run, "as run", seis_reals[run], oracle_reals[run])
    monte_carlo(run, "legacy", legacy_reals[run], oracle_reals[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_noise.csv", index=False)

# The study's numbers from each side: solutions, rotation from SCSN, grades (first realization; and
# the spread of the median over the eight)
summary = []
for run in RUNS:
    for side, reals in (("seis, as run", seis_reals[run]), ("seis, legacy", legacy_reals[run]),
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


single, one_trial = [], {}
for run in RUNS:
    o = oracle_run(run, n_trials=1)
    for side, legacy in (("as run", False), ("legacy", True)):
        s = seis_run(run, n_trials=1, legacy=legacy)
        m = s.merge(o, on="event_id", suffixes=("", "_oracle"), how="outer", indicator=True)
        both = m[m._merge == "both"].copy()
        both["rotation"] = both.event_id.map(rotations(s, o))
        sampled = both.n_acceptable > 500  # seis's count; hash_seis prints at most 500
        rot, gp = both.rotation.to_numpy(), (both.probability - both.probability_oracle).abs().to_numpy()
        # test_hash.py compares the probabilities as printed, two digits, to 0.01
        printed = (both.probability_printed - both.probability_printed_oracle).abs().round(2).to_numpy()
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
                tolerance=.04, observed=largest(printed[~unsampled]), met=at_most(printed[~unsampled], .04)),
            "largest probability difference as printed, not sampled": dict(
                tolerance=.01, observed=largest(printed[unsampled]), met=at_most(printed[unsampled], .01)),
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


# One trial, eight realizations of each side (seis.source.hash.legacy): on the events HASH
# samples, nothing but the random subsets differs, so they are compared with the original's own
# spread, by diff_mc.rs's scatter rules (1.25 times the original against itself, plus 1 degree, 0.01).
single_noise, one_trial_sampled = [], {}
for run in RUNS:
    o = oracle_realizations(run, 1)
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

save("oracle_tolerances", {
    "source": "seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis e56d6aa): the one-trial "
              "limits of tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    "oracle": "hash_seis (SEIS_BIN_DIR: seis's scripts/build_reference.sh at e56d6aa, -O3), as "
              "seis.test.reference.hash.focal_mechanisms runs it",
    "monte_carlo": mc_limits, "one_trial": one_trial,
    "one_trial_sampled": dict(
        note="one trial, eight realizations of each side (seis.source.hash.legacy), the events with more "
             "than 500 acceptable mechanisms, which HASH samples at random; diff_mc.rs's scatter rules",
        runs=one_trial_sampled),
    "realizations": dict(
        count=REALIZATIONS, seis_seeds=list(range(REALIZATIONS)),
        oracle="one run of hash_seis on the run's events written eight times in a row: both random streams run on, "
               f"none restarts, and no draw of RAN_NORM (period {RAN_NORM_PERIOD:,} draws) is used twice")})
