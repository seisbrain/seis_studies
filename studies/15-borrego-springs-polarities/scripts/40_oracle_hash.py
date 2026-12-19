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
4. The two default runs, whose 8 events are fewer than diff_mc.rs's 10: event by event, 32
   realizations of each side, a permutation test of whether seis's mechanisms are distributed as
   the original's, and diff_mc.rs's scatter rule per event.

The original's realizations: HASH has no seed. Its depth perturbations come from RAN_NORM
(util_subs.f), twelve draws of a linear congruential generator of period 120,050 per normal draw,
nmc - 1 normal draws for every event read; its random subsets from the compiler's rand(0). Both
restart with every run of hash_seis. So the realizations are one run on copies of the events: both
streams run on through the copies, and no stretch of RAN_NORM's is used twice (asserted).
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


def lcg_period(state=314159, a=2311, c=25367, m=120050):
    """The period of RAN_NORM's generator from its first state (util_subs.f: jran = mod(jran*ia + ic, im))."""
    first = x = (state * a + c) % m
    n = 1
    while (x := (x * a + c) % m) != first:
        n += 1
    return n


RAN_NORM_PERIOD = lcg_period()


def oracle_realizations(run, n_trials, copies, keep=None):
    """The original's `copies` realizations of `run`, each a table of preferred solutions as rows()
    gives them: one run of hash_seis, through the wrapper, on the run's events followed by copies - 1
    copies of the events in `keep` (every event if None), so that neither random stream restarts.
    Every copy is read by the wrapper itself (its index mapped back to the event's), and copy 0, the
    ordinary run, is checked against a separate ordinary run."""
    plain = oracle_run(run, n_trials)
    run_, out = reference_core._run, []

    def repeated(inputs, *args, **kwargs):
        if not out:
            ids = [str(x).split("=")[-1] for x in inputs.events.event_id]
            later = [i for i, e in enumerate(ids) if keep is None or e in keep]
            assert keep is None or len(later) == len(keep), run
            order = list(range(len(ids))) + later * (copies - 1)
            copy = [0] * len(ids) + [1 + k // len(later) for k in range(len(later) * (copies - 1))]
            # RAN_NORM: 12 draws per normal, n_trials - 1 normals for every event read (tables mode)
            assert 12 * (n_trials - 1) * len(order) <= RAN_NORM_PERIOD, (run, n_trials, copies)
            start, end = inputs.offsets[:-1], inputs.offsets[1:]
            many = dataclasses.replace(
                inputs, events=inputs.events.iloc[order].reset_index(drop=True),
                observations=pd.concat([inputs.observations.iloc[start[i]:end[i]] for i in order], ignore_index=True),
                offsets=np.r_[0, np.cumsum([end[i] - start[i] for i in order])])
            per_copy = [[] for _ in range(copies)]
            for m in run_(many, *args, **kwargs):
                per_copy[copy[m.index]].append(dataclasses.replace(m, index=order[m.index]))
            out.extend(per_copy)
        return out[len(reals)]

    reference_core._run, reals = repeated, []
    try:
        for _ in range(copies):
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
oracle_reals = {run: oracle_realizations(run, 30, REALIZATIONS) for run in RUNS}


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
    sol = [r.set_index("event_id").reindex(sorted(ids))[["strike", "dip", "rake", "probability"]] for r in reals]
    return int(sum(((sol[i] == sol[j]).all(axis=1)).sum() for i in range(len(sol)) for j in range(i + 1, len(sol))))


# One trial, eight realizations of each side (seis with legacy_hash_v12=True): on the events HASH
# samples, nothing but the random subsets differs, so they are compared with the original's own
# spread, by diff_mc.rs's scatter rules (1.25 times the original against itself, plus 1 degree, 0.01).
single_noise, one_trial_sampled = [], {}
for run in RUNS:
    o = oracle_realizations(run, 1, REALIZATIONS)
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
# The two default runs solve 8 events, fewer than the 10 diff_mc.rs asks for. So, per event and with
# 32 realizations of each side: are seis's mechanisms distributed as the original's? A permutation
# test of the per-event energy statistic 2 mean(seis-original) - mean(seis-seis) - mean(original-
# original), over pairs of distinct realizations (an unbiased estimate, which can be negative),
# summed over the events, against 99,999 relabellings of the 64 runs (whole runs, the same for every
# event); with two distances: the rotation angle between mechanisms (with p < 0.01, fixed before the
# first version ran) and, added after a review as a check, the Euclidean distance of the unit moment
# tensors (whose population energy distance is zero only for equal distributions of the mechanisms,
# which rotation angles do not guarantee). Per event, p-values adjusted by Holm's method, and
# diff_mc.rs's scatter limit adapted to single events (diff_mc.rs takes it over the medians of 20 to
# 30 events): the median rotation seis-original at most 1.25 times the original's own plus 1 degree.
# Outcome: "differs" if both tests give p < 0.01; "within the scatter limits" if neither does and
# every event meets the limit; "undecided" otherwise. The tests take the original's realizations,
# from stretches of its streams that do not overlap, as independent, like seis's seeds.
# Deciding: 30 trials with legacy_hash_v12=True (deviations 1 to 3 restored); reported beside it:
# as run, and one trial.
# seis's realizations are seeds 0 to 31; the original's, oracle_realizations() with the 8 events that
# have at least min_observations (8) observations written in copies 1 to 31. The other 29 have at most
# 7, so hash_seis fails them before it draws any subset, in every realization, and leaving them out
# keeps RAN_NORM within one period. Earlier versions, with 9,999 relabellings, took the original's
# realizations from runs with the events shifted cyclically (each restarts both streams, so shifts
# with the same first sampled event draw the same subsets; p = 0.0001), and then from 32 copies of
# all 37 events (412,032 of RAN_NORM's uniform draws, 3.4 periods, so realizations shared stretches
# of that uniform stream).
PER_EVENT, PERMUTATIONS, ALPHA = 32, 99999, 0.01


def same_solutions(x, y):
    """The same events with the same angles and probabilities."""
    m = x.merge(y, on="event_id", suffixes=("", "_y"))
    return len(m) == len(x) == len(y) and all(np.array_equal(m[c], m[c + "_y"]) for c in ("strike", "dip", "rake",
                                                                                          "probability"))


def rotation_matrix(reals, ids):
    """Per event of ids, the rotation (degrees) between every two of the realizations."""
    sol = [r.set_index("event_id").loc[ids, ["strike", "dip", "rake"]].to_numpy() for r in reals]
    out = np.zeros((len(ids), len(reals), len(reals)))
    for i in range(len(reals)):
        for j in range(i + 1, len(reals)):
            out[:, i, j] = out[:, j, i] = [source.kagan_angle(*a, *b) for a, b in zip(sol[i], sol[j])]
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
default_runs, default_rows = {}, []
for run in ("automatic", "restricted"):
    with warnings.catch_warnings():  # the wrapper collects them so: all 37 events go to hash.inp
        warnings.simplefilter("ignore")
        written = collect(events(run), inv, True, sp_ratios=None, takeoff_uncertainty=0.0,
                          bottom=float(model["depth"].values[0]) + MAX_TABLE_DEPTH)
    assert len(written.events) == len(t.events) == 37 and not written.skipped, run
    keep = {str(e).split("=")[-1] for e, n in zip(written.events.event_id, np.diff(written.offsets))
            if n >= MIN_OBSERVATIONS}
    theirs = {n: oracle_realizations(run, n, PER_EVENT, keep) for n in (30, 1)}
    pd.testing.assert_frame_equal(theirs[30][0], oracle_reals[run][0])
    default_runs[run] = {}
    for mode, n_trials, legacy in (("30 trials, legacy_hash_v12=True", 30, True), ("30 trials, as run", 30, False),
                                   ("one trial, legacy_hash_v12=True", 1, True)):
        mine = [seis_run(run, n_trials=n_trials, seed=k, legacy=legacy) for k in range(PER_EVENT)]
        # every realization of both sides solves exactly the 8 events: none drops out of the comparison
        assert all(set(r.event_id) == keep for r in mine + theirs[n_trials]), (run, mode)
        both = sorted(set.intersection(*(set(r.event_id) for r in mine + theirs[n_trials])))
        d = tensor_distances(mine + theirs[n_trials], both)
        rot = rotation_matrix(mine + theirs[n_trials], both)
        first = np.r_[np.ones(PER_EVENT, bool), np.zeros(PER_EVENT, bool)]
        rng = np.random.default_rng(2026)
        masks = np.array([rng.permutation(first) for _ in range(PERMUTATIONS)])
        p_value = {}
        for name, dist in (("rotation angles", rot), ("moment tensors", d)):
            assert np.array_equal(np.diagonal(dist, axis1=1, axis2=2), np.zeros((len(both), 2 * PER_EVENT)))
            observed = energy(dist, first)
            relabelled = energies(dist, masks)
            assert np.allclose(energies(dist, first[None])[0], observed, rtol=0, atol=1e-9)
            assert np.allclose(relabelled[:3], [energy(dist, x) for x in masks[:3]], rtol=0, atol=1e-9)
            tie = 1e-9 * max(1.0, float(np.abs(observed).sum()))
            p_value[name] = (1 + int((relabelled.sum(axis=1) >= observed.sum() - tie).sum())) / (PERMUTATIONS + 1)
            if name == "rotation angles":
                p_each = (1 + (relabelled >= observed - 1e-9).sum(axis=0)) / (PERMUTATIONS + 1)
                energy_each = observed
        p_holm = holm(p_each)
        iu = np.triu_indices(PER_EVENT, 1)
        within = []
        for k, e in enumerate(both):
            oo, ss = rot[k, PER_EVENT:, PER_EVENT:][iu], rot[k, :PER_EVENT, :PER_EVENT][iu]
            so = rot[k, :PER_EVENT, PER_EVENT:]
            limit = 1.25 * float(np.median(oo)) + 1
            within.append(bool(np.median(so) <= limit))
            default_rows.append(dict(run=run, mode=mode, event_id=e,
                                     median_seis_oracle=float(np.median(so)), median_oracle_oracle=float(np.median(oo)),
                                     median_seis_seis=float(np.median(ss)), scatter_limit=limit,
                                     within_scatter_limit=within[-1],
                                     oracle_oracle_90th_percentile=float(np.percentile(oo, 90)),
                                     energy=float(energy_each[k]), p=float(p_each[k]), p_holm=float(p_holm[k])))
        rejects = [p < ALPHA for p in p_value.values()]
        outcome = ("differs" if all(rejects) else "within the scatter limits" if not any(rejects) and all(within)
                   else "undecided")

        def test(name, reason):
            p = p_value[name]
            return dict(tolerance=f"p >= {ALPHA}", observed=p, met=bool(p >= ALPHA),
                        monte_carlo_standard_error=float(np.sqrt(p * (1 - p) / PERMUTATIONS)), reason=reason)

        default_runs[run][mode] = dict(
            events=len(both), realizations=PER_EVENT, identical_original_pairs=identical_pairs(theirs[n_trials], both),
            test=test("rotation angles", "permutation test of the summed energy statistic of the rotation angles "
                                         "between mechanisms, 99,999 relabellings of whole runs; fixed before the "
                                         "first version ran"),
            test_with_moment_tensors=test("moment tensors", "the same test on the Euclidean distances of the unit "
                                                            "moment tensors; added after a review, as a check"),
            events_within_scatter_limit=f"{sum(within)} of {len(within)}", outcome=outcome,
            events_below_alpha_holm=int((p_holm < ALPHA).sum()), events_below_alpha_unadjusted=int((p_each < ALPHA).sum()))
pd.DataFrame(default_rows).to_csv(OUT / "oracle_default_runs.csv", index=False)
save("oracle_tolerances", {
    "source": "seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis bbe14a0): the one-trial "
              "limits of tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    "oracle": "hash_seis (SEIS_BIN_DIR: seis's scripts/build_reference.sh at bbe14a0, -O3, without the per-file "
              "flags seis PR #47 added later; with them its output was byte-identical on all 33 calls of this script, "
              "REPRODUCE.md), as "
              "seis.test.reference.hash.focal_mechanisms runs it",
    "monte_carlo": mc_limits, "one_trial": one_trial,
    "one_trial_sampled": dict(
        note="one trial, eight realizations of each side (seis with legacy_hash_v12=True), the events with more "
             "than 500 acceptable mechanisms, which HASH samples at random; diff_mc.rs's scatter rules",
        runs=one_trial_sampled),
    "realizations": dict(
        count=REALIZATIONS, seis_seeds=list(range(REALIZATIONS)),
        oracle="one run of hash_seis on the run's events written eight times in a row: both random streams run on, "
               f"none restarts, and RAN_NORM (period {RAN_NORM_PERIOD:,} draws) is used once at most"),
    "default_runs_per_event": dict(
        note="the two default runs, 32 realizations of each side (the original: one hash_seis run of the 37 events "
             "and then 31 copies of the 8 with at least 8 observations, both random streams running on, RAN_NORM "
             "within one period; seis: seeds 0 to 31); deciding: 30 trials, legacy_hash_v12=True; outcome: "
             "differs if both tests give p < 0.01, within the scatter limits if neither does and every event "
             "meets diff_mc.rs's scatter limit adapted to single events, undecided otherwise; per-event p-values "
             "(rotation angles) adjusted by Holm's method",
        runs=default_runs)})
