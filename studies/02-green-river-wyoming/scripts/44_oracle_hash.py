# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the mechanisms: HASH v1.2 on the polarities, stations, model and settings seis received.

The oracle is hash_seis, the driver seis's scripts/build_reference.sh builds around HASH v1.2's
unchanged subroutines, here built by scripts/43_build_hash.sh with the flags of seis#47
(-fno-automatic for fmamp_subs.f, -finit-integer=1 for uncert_subs.f: HASH reads two locals before
it sets them), run as seis's oracle tests run it (seis.test.reference.hash.focal_mechanisms), on
the four HASH runs of the study:

- mechanisms: scripts/15_polarity_mechanisms.py's run on the merged polarities (gaps 180/90, at
  least 6 polarities, 300 km), the page's 60 mechanisms;
- collapses: its run on the 1995 and 2000 collapses with the azimuthal gap relaxed to 300 and
  450 km;
- uuss_fixed_terms and uuss_free_terms: scripts/10_hash_uu.py's runs on the UUSS polarities of the
  two Hypoinverse catalogs.

The study ran seis with its default legacy_hash_v12=False, which fixes three bugs of HASH v1.2
(seis's PORTING.md for HASH, deviations 1 to 3); legacy_hash_v12=True restores them, so seis is
also run that way, as the like-for-like comparison. The comparisons follow study 15
(scripts/40_oracle_hash.py there):

1. seis as run: the copy of each step reproduces the study's mechanisms.
2. Thirty trials, as the study ran them: eight realizations of each side (the original's single
   random stream moved on by reordering the events, seis's seeds 0 to 7), compared with the
   statistics and limits of seis's Monte-Carlo test diff_mc.rs, which decide only with at least
   10 events solved in every realization.
3. One trial (nothing random but the random subsets of events with more than 500 acceptable
   mechanisms): seis's one-trial test limits (tests/oracle_tests/test_hash.py), and on the sampled
   events eight realizations of each side against the original's own spread. The original's random
   stream moves on only by reordering the events it solves, so the shifts move those events alone;
   a run of fewer than 10 events (the two collapses) is instead preceded by k other events that
   draw random numbers under that run's settings even with one trial, whose results are dropped.
   The collapses, two events, do not meet the mean-rotation limit with the eight realizations,
   each measured from the first. A follow-up experiment therefore gives them 48 realizations of
   each side with one trial: the mean-rotation and probability limits over all pairs, and per
   event a permutation test (energy distance on the rotations, 4,999 permutations) that finds a
   difference between the two sides' solutions at p <= 0.01. It decides the collapses' verdict;
   the statistics of the eight are reported too, and every solution is in
   oracle_hash_realizations.csv.
4. The page's numbers from each side (first realization, and their range over the eight).
5. The synthetic implosion of repro/f_hash_implosion.py (seis's example, every P polarity negative,
   HASH's defaults): eight realizations of each side against the Monte-Carlo limits.

Writes results/oracle_hash_mechanisms.csv, oracle_hash_noise.csv, oracle_hash_single_trial.csv,
oracle_hash_realizations.csv, oracle_hash_summary.csv and oracle_hash.json.
"""

import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import pandas as pd
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
from common import OUT, load_inventory, load_tables, uuss_model
from seis import core, examples, source
from seis.test.reference.hash import focal_mechanisms as original

STUDY = Path(__file__).resolve().parents[1]
BUILD = STUDY / "build" / "hash"
if not (BUILD / "hash_seis").exists():
    raise SystemExit("build the oracle first: scripts/43_build_hash.sh")
os.environ["SEIS_BIN_DIR"] = str(BUILD)
REALIZATIONS = 8
LEAST = 10  # the events diff_mc.rs needs in every realization before its limits decide
MANY = 48  # one-trial realizations of a run with fewer
DEC = ["positive", "negative"]
KW = dict(max_azimuthal_gap=180.0, max_takeoff_gap=90.0, max_distance=300000.0, min_observations=6)
RELAXED = dict(max_azimuthal_gap=300.0, max_takeoff_gap=90.0, max_distance=450000.0, min_observations=6)
COLLAPSES = ("uu50109970", "uu50194715")


def strict(x):
    """NaN as null, for JSON."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    return x


# --- the inputs, as the study's scripts build them --------------------------------------------
tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
model = uuss_model(datum=1990.0)
cat = hyp["catalogs"]["fixed_terms"]
pw = pd.read_pickle(OUT / "polarity_wf.pkl").set_index("resource_id")
pref = cat.origins[cat.origins.preferred]
parr = cat.arrivals[cat.arrivals.origin_id.isin(pref.resource_id)][["pick_id", "phase"]]
picks = cat.picks.merge(parr.rename(columns={"pick_id": "resource_id"}), on="resource_id", how="left",
                        validate="one_to_one")
picks["phase_hint"] = picks["phase_hint"].where(picks["phase_hint"] != "", picks["phase"].fillna(""))
picks = picks.drop(columns="phase")
seis_pol = picks.resource_id.map(pw.polarity)
picks = picks.assign(polarity=picks.polarity.where(
    picks.polarity.isin(DEC), seis_pol.where(seis_pol.isin(DEC), picks.polarity)))
cat_m = core.EventTables(**{**cat.as_dict(), "picks": picks})
collapse_ids = [e for e, c in cid.items() if c in COLLAPSES]
RUNS = {
    "mechanisms": (cat_m, KW),
    "collapses": (cat_m.select(collapse_ids), RELAXED),
    "uuss_fixed_terms": (hyp["catalogs"]["fixed_terms"], KW),
    "uuss_free_terms": (hyp["catalogs"]["free_terms"], KW),
}
groups = pickle.load(open(OUT / "polarity_mechanisms.pkl", "rb"))["per_event"].group
committed = {
    "mechanisms": pickle.load(open(OUT / "polarity_mechanisms.pkl", "rb"))["hash"].reset_index(),
    "collapses": pickle.load(open(OUT / "polarity_mechanisms.pkl", "rb"))["collapses"],
    "uuss_fixed_terms": pickle.load(open(OUT / "hash_uu.pkl", "rb"))["fixed_terms"],
    "uuss_free_terms": pickle.load(open(OUT / "hash_uu.pkl", "rb"))["free_terms"],
}
# the events each run solves: the original's random stream is moved on by reordering them
SOLVED = {run: set(committed[run].event_id) for run in RUNS}
# Realization k of the original: its events shifted by k * (n // 8) among the n it solves. A run of
# few events (the 2 collapses) is preceded instead by the first k of LEADS (below).
FEW = {run for run in RUNS if len(SOLVED[run]) < LEAST}
SHIFTS = {run: [k * (len(SOLVED[run]) // REALIZATIONS) for k in range(REALIZATIONS)] for run in RUNS if run not in FEW}


def shifted(catalog, shift, among):
    """``catalog`` with the events of ``among`` (event IDs) cyclically shifted by ``shift`` among
    their own positions (every other event and table unchanged). With one trial only events with more
    than 500 acceptable mechanisms draw random numbers, so the events HASH does not solve, which then
    draw none, stay where they are."""
    if not shift:
        return catalog
    d = catalog.as_dict()
    ev = d["events"]
    pos = np.flatnonzero(ev.event_id.isin(among).to_numpy())
    order = np.arange(len(ev))
    order[pos] = np.roll(pos, -shift)
    d["events"] = ev.iloc[order].reset_index(drop=True)
    return core.EventTables(**d)


def rows(result):
    """The preferred solutions of a result, by event ID."""
    fm = core.to_tables(result).focal_mechanisms
    fm = fm[fm.preferred]
    out = []
    for f in fm.itertuples():
        comment = str(f.comments)
        rms = re.search(r"fault plane uncertainty (\d+) deg", comment)
        aux = re.search(r"auxiliary plane uncertainty (\d+) deg", comment)
        n_acc = re.search(r"acceptable mechanisms (\d+)", comment)
        out.append(dict(event_id=f.event_id, comcat_id=cid.get(f.event_id), grade=f.quality, n=f.station_polarity_count,
                        misfit=f.misfit, probability=f.probability, strike=f.strike_1, dip=f.dip_1, rake=f.rake_1,
                        p_plunge=f.p_plunge, rms_angle=int(rms[1]) if rms else np.nan,
                        aux_rms_angle=int(aux[1]) if aux else np.nan,
                        n_acceptable=int(n_acc[1]) if n_acc else np.nan, gap=f.azimuthal_gap))
    return pd.DataFrame(out, columns=["event_id", "comcat_id", "grade", "n", "misfit", "probability", "strike", "dip",
                                      "rake", "p_plunge", "rms_angle", "aux_rms_angle", "n_acceptable", "gap"])


def leads():
    """The events that can come before the collapses to move the original's stream on: those that
    the original and seis (as run and legacy) solve with more than 500 acceptable mechanisms in one
    trial at the collapses' settings, so that HASH draws its random 500 of them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = {key: int(v) if "gap" in key else v for key, v in RELAXED.items()}
        solved = set(rows(original(cat_m, inv, model, **kw, n_trials=1)).event_id)
        for legacy in (False, True):
            r = rows(hash.focal_mechanisms(cat_m, inv, model, **RELAXED, n_trials=1, seed=0, legacy_hash_v12=legacy))
            solved &= set(r.event_id[r.n_acceptable > 500])
    return sorted(solved - set(collapse_ids))


LEADS = leads()
assert len(LEADS) >= MANY - 1, len(LEADS)


def seis_run(run, n_trials=30, seed=0, legacy=False):
    catalog, kw = RUNS[run]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rows(hash.focal_mechanisms(catalog, inv, model, **kw, n_trials=n_trials, seed=seed,
                                          legacy_hash_v12=legacy))


def realization(run, k):
    """The catalog the original gets for its realization k of ``run`` (k = 0: the catalog as run)."""
    catalog = RUNS[run][0]
    if run not in FEW:
        return shifted(catalog, SHIFTS[run][k], SOLVED[run])
    if not k:
        return catalog
    own = list(catalog.events.event_id)
    d = cat_m.select(LEADS[:k] + own).as_dict()
    ev = d["events"]
    d["events"] = pd.concat([ev[~ev.event_id.isin(own)], ev[ev.event_id.isin(own)]], ignore_index=True)
    return core.EventTables(**d)


def oracle_run(run, n_trials=30, k=0):
    """The original's realization k of ``run``, on the run's own events."""
    catalog, kw = RUNS[run]
    kw = {key: int(v) if "gap" in key else v for key, v in kw.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rows(original(realization(run, k), inv, model, **kw, n_trials=n_trials))
    return out[out.event_id.isin(catalog.events.event_id)].reset_index(drop=True)


def rotations(x, y):
    """Minimum rotation between the preferred mechanisms of x and y, by event."""
    m = x.merge(y, on="event_id", suffixes=("_x", "_y"))
    return pd.Series([source.kagan_angle(r.strike_x, r.dip_x, r.rake_x, r.strike_y, r.dip_y, r.rake_y)
                      for r in m.itertuples()], index=m.event_id, dtype=float)


# --- 1. seis as run -----------------------------------------------------------------------------
as_run = {}
for run in RUNS:
    s = seis_run(run)
    study = committed[run]
    m = study.merge(s, on="event_id", suffixes=("", "_seis"))
    assert len(m) == len(study) == len(s), run
    for a, b in (("strike_1", "strike"), ("dip_1", "dip"), ("rake_1", "rake"), ("misfit", "misfit_seis"),
                 ("p_plunge", "p_plunge_seis")):
        assert np.allclose(m[a], m[b], rtol=0, atol=1e-9), (run, a)
    assert (m.quality == m.grade).all() and (m.station_polarity_count == m.n).all(), run
    as_run[run] = s
print({run: len(s) for run, s in as_run.items()})

# --- 2. Thirty trials: eight realizations of each side ------------------------------------------
seis_reals = {run: [as_run[run]] + [seis_run(run, seed=k) for k in range(1, REALIZATIONS)] for run in RUNS}
legacy_reals = {run: [seis_run(run, seed=k, legacy=True) for k in range(REALIZATIONS)] for run in RUNS}
oracle_reals = {run: [oracle_run(run, k=k) for k in range(REALIZATIONS)] for run in RUNS}


def upper_median(v):
    v = np.sort(np.asarray(v, float))
    return float(v[min(int(len(v) * 0.5), len(v) - 1)])


def uncertainty(r):
    return (r.rms_angle + r.aux_rms_angle) / 2


def pair_stats(x, y):
    m = x.assign(var=uncertainty(x)).merge(y.assign(var=uncertainty(y)), on="event_id")
    rot = rotations(x, y)
    return dict(median=upper_median(rot), mean=float(rot.mean()), largest=float(rot.max()),
                probability=float((m.probability_x - m.probability_y).abs().mean()),
                uncertainty=float((m.var_x - m.var_y).abs().mean()), grades=int((m.grade_x != m.grade_y).sum()),
                failures=len(set(x.event_id) ^ set(y.event_id)), identical=bool((rot < 1e-6).all()))


def bias(s, o, k):
    """diff_mc.rs's bias test: seis's mean minus the oracle's over the realizations, averaged over the
    events both always solve, and its standard error sqrt((sd_o^2 + sd_r^2) / (2 R) / n)."""
    col = (lambda r: r.set_index("event_id").probability) if k == "probability" else (
        lambda r: uncertainty(r).set_axis(r.event_id))
    a = pd.concat([col(r) for r in s], axis=1, join="inner")
    b = pd.concat([col(r) for r in o], axis=1, join="inner")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d = a.mean(axis=1) - b.mean(axis=1)
    sd_o = np.std(np.concatenate([(b.iloc[:, j] - b.iloc[:, 0]).to_numpy() for j in range(1, b.shape[1])]), ddof=1)
    sd_r = np.std(np.concatenate([(a.iloc[:, j] - a.iloc[:, 0]).to_numpy() for j in range(1, a.shape[1])]), ddof=1)
    se = np.sqrt((sd_o**2 + sd_r**2) / (2 * a.shape[1]) / len(d))
    return float(d.mean()), float(se), len(d)


noise, mc_limits = [], {}


def monte_carlo(run, side, s, o):
    pairs = {"oracle-oracle": [(o[0], o[k]) for k in range(1, REALIZATIONS)],
             "seis-seis": [(s[0], s[k]) for k in range(1, REALIZATIONS)],
             "seis-oracle": [(s[k], o[k]) for k in range(REALIZATIONS)]}
    means = {}
    for kind, pp in pairs.items():
        stt = [pair_stats(x, y) for x, y in pp]
        means[kind] = {k: float(np.mean([x[k] for x in stt])) for k in stt[0] if k not in ("largest", "identical")}
        noise.append(dict(run=run, seis=side, pair=kind, pairs=len(pp),
                          **{f"mean_{k}": v for k, v in means[kind].items()},
                          largest_rotation=max(x["largest"] for x in stt),
                          identical_pairs=sum(x["identical"] for x in stt)))
    so, oo = means["seis-oracle"], means["oracle-oracle"]
    limits = {f"{k} ({what})": (1.25 * oo[k] + add, so[k]) for k, what, add in (
        ("median", "median rotation, degrees", 1), ("mean", "mean rotation, degrees", 1),
        ("probability", "mean absolute probability difference", 0.01),
        ("uncertainty", "mean absolute difference of the planes' mean RMS angle, degrees", 0.5))}
    limits["grade disagreements"] = (oo["grades"] + 2, so["grades"])
    limits["failure disagreements"] = (oo["failures"] + 1, so["failures"])
    out = {k: dict(tolerance=tol, observed=v, met=bool(v <= tol)) for k, (tol, v) in limits.items()}
    for k in ("probability", "uncertainty"):
        b, se, n = bias(s, o, k)
        out[f"{k} bias"] = dict(tolerance=f"within 3 standard errors ({3 * se:.4f})", observed=b, events=n,
                                met=bool(abs(b) <= 3 * se))
    common = out["probability bias"]["events"]
    out["events"] = dict(tolerance=f"at least {LEAST}", observed=common, met=common >= LEAST,
                         reason="diff_mc.rs asserts at least 10 events solved in every realization before its "
                                "limits; with fewer, the limits are reported but decide nothing")
    out["all met"] = all(v["met"] for v in out.values() if isinstance(v, dict))
    out["limits met"] = all(v["met"] for k, v in out.items() if isinstance(v, dict) and k != "events")
    mc_limits.setdefault(side, {})[run] = out


AS_RUN, LEGACY = "as run (legacy_hash_v12=False)", "legacy_hash_v12=True"
for run in RUNS:
    monte_carlo(run, AS_RUN, seis_reals[run], oracle_reals[run])
    monte_carlo(run, LEGACY, legacy_reals[run], oracle_reals[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_hash_noise.csv", index=False)

pairs = []
for run in RUNS:
    s, lg, o = as_run[run], legacy_reals[run][0], oracle_reals[run][0]
    m = s.merge(o.drop(columns="comcat_id"), on="event_id", suffixes=("", "_oracle"), how="outer")
    m["comcat_id"] = m.event_id.map(cid)
    m["rotation"] = m.event_id.map(rotations(s, o))
    m["rotation_legacy"] = m.event_id.map(rotations(lg, o))
    m.insert(0, "run", run)
    pairs.append(m)
pd.concat(pairs, ignore_index=True).to_csv(OUT / "oracle_hash_mechanisms.csv", index=False)


# --- 3. One trial ---------------------------------------------------------------------------------
def largest(values):
    return float(values.max()) if len(values) else None


def at_most(values, limit):
    return bool(len(values) == 0 or values.max() <= limit)


single, one_trial = [], {}
for run in RUNS:
    o = oracle_run(run, n_trials=1)
    for side, legacy in ((AS_RUN, False), (LEGACY, True)):
        s = seis_run(run, n_trials=1, legacy=legacy)
        m = s.merge(o.drop(columns="comcat_id"), on="event_id", suffixes=("", "_oracle"), how="outer",
                    indicator=True)
        both = m[m._merge == "both"].copy()
        both["rotation"] = both.event_id.map(rotations(s, o))
        sampled = both.n_acceptable > 500  # seis's count; hash_seis prints at most 500
        rot, gp = both.rotation.to_numpy(), (both.probability - both.probability_oracle).abs().to_numpy()
        unsampled = ~sampled.to_numpy()
        # grades come from the probability, which on a sampled event depends on the random subset
        same = ((both.grade == both.grade_oracle) | sampled).to_numpy() & (both.n == both.n_oracle).to_numpy()
        # gaps: the original truncates them to whole degrees, seis as run does not (deviation 3)
        same_gap = (both.gap == both.gap_oracle) if legacy else (np.floor(both.gap) == both.gap_oracle)
        single.append(both.drop(columns="_merge").assign(run=run, seis=side, sampled=sampled))
        one_trial.setdefault(side, {})[run] = {
            "solved by both": dict(tolerance="all", observed=f"{len(both)} of {len(m)}", met=bool(len(both) == len(m))),
            "median rotation, not sampled, degrees": dict(
                tolerance="below 0.02", observed=float(np.median(rot[unsampled])) if unsampled.any() else None,
                met=bool(not unsampled.any() or np.median(rot[unsampled]) < 0.02)),
            "events above 0.1 degree, not sampled": dict(tolerance=5, observed=int((rot[unsampled] > 0.1).sum()),
                                                         met=bool((rot[unsampled] > 0.1).sum() <= 5)),
            "events above 5 degrees, not sampled": dict(tolerance=0, observed=int((rot[unsampled] > 5).sum()),
                                                        met=bool((rot[unsampled] > 5).sum() == 0)),
            "largest probability difference, not sampled": dict(
                tolerance=0.01, observed=largest(gp[unsampled]), met=at_most(gp[unsampled], 0.01)),
            "same grades (not sampled) and polarity counts": dict(tolerance="all", observed=int(same.sum()),
                                                                  met=bool(same.all())),
            "same azimuthal gaps": dict(tolerance="all", observed=int(same_gap.sum()), met=bool(same_gap.all()),
                                        reason="as run, seis's gap rounded down: the original truncates (deviation 3)"),
            "sampled events": int(sampled.sum()), "events above 0.1 degree": int((rot > 0.1).sum()),
            "largest rotation, not sampled": largest(rot[unsampled]),
            "largest rotation, sampled": largest(rot[~unsampled])}
pd.concat(single, ignore_index=True).to_csv(OUT / "oracle_hash_single_trial.csv", index=False)

# One trial, eight realizations of each side, on the sampled events: diff_mc.rs's scatter rules (1.25
# times the original against itself, plus 1 degree, 0.01).
one_trial_sampled = {}
for run, side in ((r, x) for r in RUNS for x in (AS_RUN, LEGACY)):
    o = [oracle_run(run, n_trials=1, k=k) for k in range(REALIZATIONS)]
    sr = [seis_run(run, n_trials=1, seed=k, legacy=side == LEGACY) for k in range(REALIZATIONS)]
    sampled_ids = set(sr[0].event_id[sr[0].n_acceptable > 500])
    if not sampled_ids:
        continue

    def sampled_stats(x, y):
        rot = rotations(x, y)
        rot = rot[rot.index.isin(sampled_ids)]
        m = x.merge(y, on="event_id")
        m = m[m.event_id.isin(sampled_ids)]
        return dict(median=float(rot.median()), mean=float(rot.mean()), largest=float(rot.max()),
                    probability=float((m.probability_x - m.probability_y).abs().mean()),
                    identical=bool((rot < 1e-6).all()))

    means = {}
    for kind, pp in (("oracle-oracle", [(o[0], o[k]) for k in range(1, REALIZATIONS)]),
                     ("seis-seis", [(sr[0], sr[k]) for k in range(1, REALIZATIONS)]),
                     ("seis-oracle", [(sr[k], o[k]) for k in range(REALIZATIONS)])):
        stt = [sampled_stats(x, y) for x, y in pp]
        means[kind] = {k: float(np.mean([x[k] for x in stt])) for k in ("median", "mean", "probability")}
        means[kind]["largest"] = float(max(x["largest"] for x in stt))
        means[kind]["identical pairs"] = sum(x["identical"] for x in stt)
    so, oo = means["seis-oracle"], means["oracle-oracle"]
    one_trial_sampled.setdefault(side, {})[run] = {
        "sampled events": len(sampled_ids),
        **{f"{k} ({what})": dict(tolerance=1.25 * oo[k] + add, observed=so[k], met=bool(so[k] <= 1.25 * oo[k] + add))
           for k, what, add in (("median", "mean of the median rotations, degrees", 1),
                                ("mean", "mean of the mean rotations, degrees", 1),
                                ("probability", "mean absolute probability difference", 0.01))},
        "largest rotation, seis against the original": so["largest"],
        "largest rotation, the original against itself": oo["largest"],
        "spread of each side, mean of the median rotations, degrees": {
            k: means[k]["median"] for k in ("oracle-oracle", "seis-seis")},
        "identical realization pairs": {k: means[k]["identical pairs"] for k in means}}

# The runs of few events again, a follow-up with more realizations: the mean-rotation and
# probability limits over all pairs, and per event whether a permutation test tells the two sides'
# solutions apart.
one_trial_many, realizations = {}, []
for run in sorted(FEW):
    o = pd.concat([oracle_run(run, n_trials=1, k=k).assign(k=k) for k in range(MANY)])
    realizations.append(o.assign(run=run, program="hash_seis"))
    for side in (AS_RUN, LEGACY):
        sr = pd.concat([seis_run(run, n_trials=1, seed=k, legacy=side == LEGACY).assign(k=k) for k in range(MANY)])
        realizations.append(sr.assign(run=run, program=f"seis, {side}"))
        upper, spread, tests, prob = np.triu_indices(MANY, 1), {}, {}, {}
        rng = np.random.default_rng(0)
        for event_id in sorted(RUNS[run][0].events.event_id):
            both = pd.concat([o[o.event_id == event_id], sr[sr.event_id == event_id]])
            assert len(both) == 2 * MANY, (run, side, event_id)
            planes = both[["strike", "dip", "rake"]].to_numpy(float)
            angle = np.zeros((2 * MANY, 2 * MANY))
            for i, j in zip(*np.triu_indices(2 * MANY, 1)):
                angle[i, j] = angle[j, i] = source.kagan_angle(*planes[i], *planes[j])

            def energy(order):
                a, b = order[:MANY], order[MANY:]
                return 2 * angle[np.ix_(a, b)].mean() - angle[np.ix_(a, a)].mean() - angle[np.ix_(b, b)].mean()

            observed = energy(np.arange(2 * MANY))
            p_value = (1 + sum(energy(rng.permutation(2 * MANY)) >= observed for _ in range(4999))) / 5000
            spread[event_id] = [float(x) for x in (angle[:MANY, :MANY][upper].mean(), angle[MANY:, MANY:][upper].mean(),
                                                   angle[:MANY, MANY:].mean())]
            p = both.probability.to_numpy(float)
            gap = np.abs(p[:, None] - p[None, :])
            prob[event_id] = [float(x) for x in (gap[:MANY, :MANY][upper].mean(), gap[MANY:, MANY:][upper].mean(),
                                                 gap[:MANY, MANY:].mean())]
            tests[cid[event_id]] = dict(p_value=p_value, distinct_solutions=[
                len(np.unique(x.round(3), axis=0)) for x in (planes[:MANY], planes[MANY:])],
                p_plunge_median=[float(both.p_plunge.iloc[k].median()) for k in (slice(MANY), slice(MANY, None))])
        oo, ss, so = np.mean(list(spread.values()), axis=0)
        p_oo, p_ss, p_so = np.mean(list(prob.values()), axis=0)
        one_trial_many.setdefault(side, {})[run] = {
            "realizations": MANY, "spread of each side, mean of all pairs, degrees": {"oracle-oracle": oo, "seis-seis": ss},
            "mean rotation of all pairs, degrees": dict(tolerance=1.25 * oo + 1, observed=so, met=bool(so <= 1.25 * oo + 1)),
            "spread of each side, mean absolute probability difference of all pairs": {"oracle-oracle": p_oo, "seis-seis": p_ss},
            "mean absolute probability difference of all pairs": dict(tolerance=1.25 * p_oo + 0.01, observed=p_so,
                                                                      met=bool(p_so <= 1.25 * p_oo + 0.01)),
            "the sides told apart, smallest p-value": dict(tolerance="above 0.01", observed=min(t["p_value"] for t in tests.values()),
                                                       met=all(t["p_value"] > 0.01 for t in tests.values())),
            "by event": {c: dict(**t, spread=dict(zip(("oracle-oracle", "seis-seis", "seis-oracle"), spread[e])))
                         for (c, t), e in zip(tests.items(), spread)}}


pd.concat(realizations, ignore_index=True).drop(columns="event_id").to_csv(OUT / "oracle_hash_realizations.csv", index=False)


# --- 4. The page's numbers from each side ---------------------------------------------------------
def numbers(run, r):
    out = dict(mechanisms=len(r), grades=r.grade.value_counts().sort_index().to_dict(),
               misfit_median=float(r.misfit.median()), p_plunge_median=float(r.p_plunge.median()),
               polarities=int(r.n.sum()))
    if run == "mechanisms":
        out["p_plunge_ge_45"] = int((r.p_plunge >= 45).sum())
        out["by_group_p_plunge_median"] = r.groupby(r.event_id.map(groups)).p_plunge.median().round(1).to_dict()
    if run == "collapses":
        out["solutions"] = {x.comcat_id: dict(strike=round(x.strike), dip=round(x.dip), rake=round(x.rake),
                                              p_plunge=round(x.p_plunge), grade=x.grade, misfit=round(x.misfit, 2),
                                              n=int(x.n)) for x in r.itertuples()}
    return out


summary, page = [], {}
for run in RUNS:
    for side, reals in (("seis, as run", seis_reals[run]), ("seis, legacy_hash_v12=True", legacy_reals[run]),
                        ("hash_seis", oracle_reals[run])):
        nn = [numbers(run, r) for r in reals]
        page.setdefault(run, {})[side] = dict(
            first=nn[0], p_plunge_median_range=[min(x["p_plunge_median"] for x in nn),
                                                max(x["p_plunge_median"] for x in nn)],
            misfit_median_range=[min(x["misfit_median"] for x in nn), max(x["misfit_median"] for x in nn)],
            mechanisms_range=[min(x["mechanisms"] for x in nn), max(x["mechanisms"] for x in nn)])
        summary.append(dict(run=run, program=side, mechanisms=nn[0]["mechanisms"],
                            **{f"grade_{g}": nn[0]["grades"].get(g, 0) for g in "ABCD"},
                            misfit_median=nn[0]["misfit_median"], p_plunge_median=nn[0]["p_plunge_median"],
                            p_plunge_median_lowest=page[run][side]["p_plunge_median_range"][0],
                            p_plunge_median_highest=page[run][side]["p_plunge_median_range"][1]))
pd.DataFrame(summary).to_csv(OUT / "oracle_hash_summary.csv", index=False)
# the page's numbers are seis's as run
pm = json.loads((OUT / "polarity_mechanisms.json").read_text())
first = page["mechanisms"]["seis, as run"]["first"]
assert first["mechanisms"] == pm["hash"]["mechanisms"] and first["grades"] == dict(sorted(pm["hash"]["quality"].items()))
assert round(first["misfit_median"], 2) == pm["hash"]["misfit_median"]
assert first["p_plunge_ge_45"] == pm["hash"]["p_plunge_ge_45"]
assert first["by_group_p_plunge_median"] == pm["hash"]["by_group_p_plunge_median"]
for c in pm["collapses_relaxed"]:
    got = page["collapses"]["seis, as run"]["first"]["solutions"][c["comcat_id"]]
    assert {k: got[k if k != "quality" else "grade"] for k in c if k != "comcat_id"} == {
        k: v for k, v in c.items() if k != "comcat_id"}, c


# --- 5. The synthetic implosion of repro/f_hash_implosion.py -------------------------------------
ex = examples.load()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    implosion = core.to_tables(hypo.locate(ex.catalog, ex.inventory, ex.model))
implosion = core.EventTables(**{**implosion.as_dict(), "picks": implosion.picks.assign(
    polarity=implosion.picks.polarity.where(implosion.picks.phase_hint != "P", "negative"))})


def implosion_run(seed=None, shift=None, legacy=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if shift is None:
            return rows(hash.focal_mechanisms(implosion, ex.inventory, ex.model, seed=seed, legacy_hash_v12=legacy))
        return rows(original(shifted(implosion, shift, set(implosion.events.event_id)), ex.inventory, ex.model))


imp = {AS_RUN: [implosion_run(seed=k) for k in range(REALIZATIONS)],
       LEGACY: [implosion_run(seed=k, legacy=True) for k in range(REALIZATIONS)],
       "oracle": [implosion_run(shift=k * len(implosion.events) // REALIZATIONS) for k in range(REALIZATIONS)]}
# the page: 12 mechanisms graded B to D
assert len(imp[AS_RUN][0]) == 12 and set(imp[AS_RUN][0].grade) <= {"B", "C", "D"}
for side in (AS_RUN, LEGACY):
    monte_carlo("implosion", side, imp[side], imp["oracle"])
pd.DataFrame(noise).to_csv(OUT / "oracle_hash_noise.csv", index=False)
page["implosion"] = {name: dict(mechanisms=[len(r) for r in reals],
                                grades=[dict(sorted(r.grade.value_counts().items())) for r in reals])
                     for name, reals in (("seis, as run", imp[AS_RUN]), ("seis, legacy_hash_v12=True", imp[LEGACY]),
                                         ("hash_seis", imp["oracle"]))}


# --- verdicts ---------------------------------------------------------------------------------------
def verdict(run):
    """Per run: within the one-trial limits (the implosion, HASH's defaults, has thirty trials only),
    and within the Monte-Carlo limits when they decide (10 events or more), else within those of
    the 48 realizations."""
    def ok(side):
        tests = list(one_trial[side].get(run, {}).values())
        if mc_limits[side][run]["events"]["met"]:
            tests.append(dict(met=mc_limits[side][run]["limits met"]))
        else:
            tests += one_trial_many[side][run].values()
        return all(v["met"] for v in tests if isinstance(v, dict) and "met" in v)

    if ok(AS_RUN):
        return "agrees within random variation"
    return "differs: documented deviation" if ok(LEGACY) else "differs: not explained"


verdicts = {f"hash_{run}": verdict(run) for run in [*RUNS, "implosion"]}
order = ["agrees within random variation", "differs: documented deviation", "differs: not explained"]
verdicts["hash"] = max(verdicts.values(), key=order.index)
report = dict(
    oracle="hash_seis: seis's driver around HASH v1.2's subroutines (vendor/hash at seis bbe14a0), built by "
           "scripts/43_build_hash.sh with seis's Release flags and seis#47's -fno-automatic (fmamp_subs.f) and "
           "-finit-integer=1 (uncert_subs.f), run by seis.test.reference.hash.focal_mechanisms",
    source="seis's PORTING.md for HASH, 'Differential tests and tolerances' (seis bbe14a0): the one-trial limits of "
           "tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    runs={run: dict(events=len(RUNS[run][0].events), settings=RUNS[run][1]) for run in RUNS},
    monte_carlo=mc_limits, one_trial=one_trial,
    one_trial_sampled=dict(
        note="one trial, eight realizations of each side, the events with more than 500 acceptable mechanisms, "
             "which HASH samples at random; diff_mc.rs's scatter rules",
        runs=one_trial_sampled),
    one_trial_few_events=dict(
        note=f"a follow-up: one trial, {MANY} realizations of each side, for the runs of fewer than {LEAST} events; they "
             "decide those runs' verdicts", runs=one_trial_many),
    realizations=dict(count=REALIZATIONS, oracle_event_shifts=SHIFTS,
                      oracle_leading_events={run: [cid[e] for e in LEADS[:MANY - 1]] for run in sorted(FEW)},
                      seis_seeds=list(range(REALIZATIONS))),
    page=page, verdicts=verdicts)
(OUT / "oracle_hash.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(strict(dict(page={r: {s: v.get("first", v) for s, v in p.items()} for r, p in page.items()},
                             verdicts=verdicts)), indent=1, ensure_ascii=False))
for side in (AS_RUN, LEGACY):
    for run in RUNS:
        print(side, run, {k: (v["observed"], v["tolerance"], v["met"]) for k, v in mc_limits[side][run].items()
                          if isinstance(v, dict)})
        print("  one trial", {k: (v["observed"], v["met"]) if isinstance(v, dict) else v
                              for k, v in one_trial[side][run].items()})
print(json.dumps(strict([one_trial_sampled, one_trial_many]), indent=1))
