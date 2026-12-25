# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the mechanisms: HASH v1.2 on the polarities, stations, model and settings seis received.

The oracle is hash_seis, the driver that seis's scripts/build_reference.sh builds around HASH v1.2's
unchanged subroutines (SEIS_BIN_DIR), run as seis's oracle tests run it (seis.test.reference.hash.focal_mechanisms), on the
three HASH runs of scripts/11_hash.py: SCSN's polarities on the Hypoinverse and on the GrowClust
locations, and the waveform polarities on the GrowClust locations (gaps 120 and 90 degrees, HASH's
defaults otherwise).

The study ran `hash.focal_mechanisms`, which fixes three bugs of HASH v1.2 (seis's PORTING.md for
HASH, deviations 1 to 3) and ends the rays at the mean height of the sensors, not at the model's top
(deviation 29); `hash.legacy.focal_mechanisms` does as the original, so seis is also run that way, as
the like-for-like comparison. As in study 02 (scripts/44_oracle_hash.py there):

1. seis as run: the copy of each step reproduces the study's mechanisms.
2. Thirty trials, as the study ran them: four realizations of each side (the original's single
   random stream moved on by reordering the events it solves, seis's seeds 0 to 3), compared with the
   statistics and limits of seis's Monte-Carlo test diff_mc.rs.
3. One trial, where nothing is random but the subsets of events with more than 500 acceptable
   mechanisms: seis's one-trial limits (tests/oracle_tests/test_hash.py) on the other events. The
   original truncates the azimuthal gaps to whole degrees, and reads azimuths that the wrapper
   writes to 0.001 degrees, so every event's gap is compared on the azimuths in that file; the
   count on seis's own azimuths is reported beside it.
4. The page's numbers from each side: the first realization, and the range over the four.

Writes results/oracle_hash_mechanisms.csv, oracle_hash_noise.csv and oracle_hash.json.
"""

import json
import os
import re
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
from seis import core, source
from seis.test.reference.hash import focal_mechanisms as original
from seis.test.reference.hash.core import read_output

if not (Path(os.environ.get("SEIS_BIN_DIR", "")) / "hash_seis").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
REALIZATIONS = 4
KW = dict(max_azimuthal_gap=120.0, max_takeoff_gap=90.0)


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


# --- The inputs of scripts/11_hash.py -------------------------------------------------------------------
inv, model = inventory(), hk_model()
LABELS = {"hypoinverse": "scsn_hypo", "growclust": "scsn", "waveform": "wf"}  # run: the study's file label
CATALOGS = {run: load_tables(t) for run, t in (("hypoinverse", "tables_hypo"), ("growclust", "tables_grow"),
                                              ("waveform", "tables_wfpol"))}
committed = {run: pd.read_pickle(OUT / f"hash_{label}.pkl") for run, label in LABELS.items()}
SOLVED = {run: set(committed[run].event_id) for run in CATALOGS}
SHIFTS = {run: [k * (len(SOLVED[run]) // REALIZATIONS) for k in range(REALIZATIONS)] for run in CATALOGS}
scsn = pd.read_csv(OUT / "scsn_mechanisms.csv").query("kind == 'focal-mechanism'")


def shifted(run, k):
    """The run's catalog with the events the original solves cyclically shifted among their own places,
    which moves its random stream on from event to event."""
    if not SHIFTS[run][k]:
        return CATALOGS[run]
    d = CATALOGS[run].as_dict()
    ev = d["events"]
    pos = np.flatnonzero(ev.event_id.isin(SOLVED[run]).to_numpy())
    order = np.arange(len(ev))
    order[pos] = np.roll(pos, -SHIFTS[run][k])
    d["events"] = ev.iloc[order].reset_index(drop=True)
    return core.EventTables(**d)


AXES = ["p_azimuth", "p_plunge", "t_azimuth", "t_plunge"]


def rows(result):
    """The preferred solutions of a result, by event ID."""
    fm = core.to_tables(result).focal_mechanisms
    out = []
    for f in fm[fm.preferred].itertuples():
        comment = str(f.comments)
        rms = re.search(r"fault plane uncertainty (\d+) deg", comment)
        aux = re.search(r"auxiliary plane uncertainty (\d+) deg", comment)
        n_acc = re.search(r"acceptable mechanisms (\d+)", comment)
        out.append(dict(event_id=f.event_id, grade=f.quality, n=f.station_polarity_count, misfit=f.misfit,
                        probability=f.probability, strike=f.strike_1, dip=f.dip_1, rake=f.rake_1,
                        **{c: getattr(f, c) for c in AXES}, rms_angle=int(rms[1]) if rms else np.nan,
                        aux_rms_angle=int(aux[1]) if aux else np.nan,
                        n_acceptable=int(n_acc[1]) if n_acc else np.nan, gap=f.azimuthal_gap))
    return pd.DataFrame(out)


def seis_run(run, n_trials=30, seed=0, legacy=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = hash.legacy if legacy else hash
        return rows(program.focal_mechanisms(CATALOGS[run], inv, model, **KW, n_trials=n_trials, seed=seed).catalog)


def oracle_run(run, n_trials=30, k=0, workdir=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rows(original(shifted(run, k), inv, model, **{a: int(v) for a, v in KW.items()}, n_trials=n_trials,
                             workdir=workdir))


def oracle_run_on_file(run):
    """The original with one trial, and each event's azimuthal gap from the azimuths in its input file,
    with the rays folded as GET_GAP does: in double precision (``gap_file``), and by GET_GAP's own steps in single
    precision, cut to whole degrees (``gap_single``)."""
    with tempfile.TemporaryDirectory() as work:
        out = oracle_run(run, n_trials=1, workdir=work)
        lines = iter((Path(work) / "hash.inp").read_text().splitlines())
        azimuths = [[float(next(lines).split()[0]) for _ in range(int(head.split()[1]))] for head in lines]
        mechs, _, rays = read_output(Path(work) / "hash.out")
    solved = [m for m in mechs if m.solution == 1 and m.quality not in ("E", "F") and m.strike < 999]
    assert [int(m.azimuthal_gap) for m in solved] == out.gap.astype(int).tolist(), run  # the same events, in order
    gaps, single = {}, {}
    for k, r in rays.groupby("event_index"):
        a = np.array([azimuths[k][i] for i in r.observation]) + np.where(r.takeoff_hash > 90, 180, 0)
        a = np.sort(a % 360)
        gaps[k] = round(float(max(np.diff(a).max(initial=0), a[0] - a[-1] + 360)), 3)
        a = np.array([azimuths[k][i] for i in r.observation], np.float32)
        down = (r.takeoff_hash > 90).to_numpy()
        a[down] -= np.float32(180)
        a[a < 0] += np.float32(360)
        a = np.sort(a)
        single[k] = int(np.append(np.diff(a), a[0] - a[-1] + np.float32(360)).max())
    return out.assign(gap_file=[gaps[m.index] for m in solved], gap_single=[single[m.index] for m in solved])


def rotations(x, y):
    """Minimum rotation between the preferred mechanisms of x and y, by event."""
    m = x.merge(y, on="event_id", suffixes=("_x", "_y"))
    return pd.Series([source.kagan_angle(r.strike_x, r.dip_x, r.rake_x, r.strike_y, r.dip_y, r.rake_y)
                      for r in m.itertuples()], index=m.event_id, dtype=float)


# --- 1. seis as run -----------------------------------------------------------------------------------
as_run = {}
for run in CATALOGS:
    s = as_run[run] = seis_run(run)
    m = committed[run].merge(s, on="event_id", suffixes=("", "_seis"))
    assert len(m) == len(committed[run]) == len(s), run
    for a, b in (("strike_1", "strike"), ("dip_1", "dip"), ("rake_1", "rake"), ("misfit", "misfit_seis"),
                 *((c, f"{c}_seis") for c in AXES)):
        assert np.allclose(m[a], m[b], rtol=0, atol=1e-9), (run, a)
    assert (m.quality == m.grade).all() and (m.station_polarity_count == m.n).all(), run
print({run: len(s) for run, s in as_run.items()}, flush=True)

# --- 2. Thirty trials: four realizations of each side -----------------------------------------------------
seis_reals = {run: [as_run[run]] + [seis_run(run, seed=k) for k in range(1, REALIZATIONS)] for run in CATALOGS}
legacy_reals = {run: [seis_run(run, seed=k, legacy=True) for k in range(REALIZATIONS)] for run in CATALOGS}
with ThreadPoolExecutor(3) as pool:  # hash_seis is serial: three processes at a time
    jobs = {run: [pool.submit(oracle_run, run, k=k) for k in range(REALIZATIONS)] for run in CATALOGS}
    single = {run: pool.submit(oracle_run_on_file, run) for run in CATALOGS}
    oracle_reals = {run: [j.result() for j in jobs[run]] for run in CATALOGS}
    oracle_single = {run: single[run].result() for run in CATALOGS}
print("original done", flush=True)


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
    # the scatter of these counts: of every two realizations of the original, and of seis against each of them
    out["grade disagreements"] |= {
        "of each two realizations of the original": sorted(pair_stats(x, y)["grades"] for x, y in combinations(o, 2)),
        "of each of seis's with each of the original's": sorted(pair_stats(x, y)["grades"] for x in s for y in o)}
    for k in ("probability", "uncertainty"):
        b, se, n = bias(s, o, k)
        out[f"{k} bias"] = dict(tolerance=f"within 3 standard errors ({3 * se:.4f})", observed=b, events=n,
                                met=bool(abs(b) <= 3 * se))
    common = out["probability bias"]["events"]
    out["events"] = dict(tolerance="at least 10", observed=common, met=common >= 10,
                         reason="diff_mc.rs asserts at least 10 events solved in every realization before its "
                                "limits; with fewer, the limits are reported but decide nothing")
    out["all met"] = all(v["met"] for v in out.values() if isinstance(v, dict))
    out["limits met"] = all(v["met"] for k, v in out.items() if isinstance(v, dict) and k != "events")
    mc_limits.setdefault(side, {})[run] = out


AS_RUN, LEGACY = "as run", "hash.legacy"
for run in CATALOGS:
    monte_carlo(run, AS_RUN, seis_reals[run], oracle_reals[run])
    monte_carlo(run, LEGACY, legacy_reals[run], oracle_reals[run])
pd.DataFrame(noise).to_csv(OUT / "oracle_hash_noise.csv", index=False)

# --- 3. One trial -------------------------------------------------------------------------------------------
one_trial = {}
for run in CATALOGS:
    o = oracle_single[run]
    for side, legacy in ((AS_RUN, False), (LEGACY, True)):
        s = seis_run(run, n_trials=1, legacy=legacy)
        m = s.merge(o, on="event_id", suffixes=("", "_oracle"), how="outer", indicator=True)
        both = m[m._merge == "both"]
        rest = both[both.n_acceptable <= 500]  # seis's count; hash_seis prints at most 500
        rot = rest.event_id.map(rotations(s, o)).to_numpy(float)
        gp = (rest.probability - rest.probability_oracle).abs()
        # the original truncates the gaps to whole degrees, seis as run does not (deviation 3), and its rays end at
        # the mean height of the sensors, not at the model's top (deviation 29), which turns some of them over
        gaps = (both.gap == both.gap_oracle) if legacy else (np.floor(both.gap) == both.gap_oracle)
        on_file = np.floor(both.gap_file) == both.gap_oracle
        same = (rest.grade == rest.grade_oracle) & (rest.n == rest.n_oracle)
        limits = {"solved by both": ("all", f"{len(both)} of {len(m)}", len(both) == len(m)),
                  "median rotation, not sampled, degrees": ("below 0.02", float(np.median(rot)), np.median(rot) < 0.02),
                  "events above 0.1 degree, not sampled": (5, int((rot > 0.1).sum()), (rot > 0.1).sum() <= 5),
                  "events above 5 degrees, not sampled": (0, int((rot > 5).sum()), not (rot > 5).any()),
                  "largest probability difference, not sampled": (0.01, float(gp.max()), gp.max() <= 0.01),
                  "same grades and polarity counts, not sampled": ("all", int(same.sum()), same.all()),
                  "same azimuthal gaps, in whole degrees, on the azimuths in the original's file": (
                      "all", int(on_file.sum()), on_file.all())}
        one_trial.setdefault(side, {})[run] = {k: dict(tolerance=t, observed=v, met=bool(ok)) for k, (t, v, ok) in limits.items()} | {
            "same azimuthal gaps, in whole degrees, on seis's azimuths": int(gaps.sum()),
            # as run, seis's gaps are those of the file's azimuths, to the rounding of two of them, except where the ray
            # to a station ends at another height than the original's (deviation 29) and so on the other side
            **({} if legacy else {"seis's own gaps within 0.001 degree of those on the azimuths in the file": int(
                ((both.gap - both.gap_file).abs() <= 0.001 + 1e-9).sum())}),
            "gaps of the original that its steps give in single precision, of those that differ in the file": [
                int((both.gap_single == both.gap_oracle)[~on_file].sum()), int((~on_file).sum())],
            "gaps that differ on seis's azimuths": [comcat_id(e) for e in both.event_id[~gaps]],
            "gaps that differ on the azimuths in the file: event, degrees, the original's": [
                [comcat_id(e), float(g), int(w)] for e, g, w in both.loc[~on_file, ["event_id", "gap_file", "gap_oracle"]].itertuples(index=False)],
            "events not sampled": len(rest), "sampled events": len(both) - len(rest), "largest rotation, not sampled": float(rot.max())}

pairs = []
for run in CATALOGS:
    s, o = as_run[run], oracle_reals[run][0]
    m = s.merge(o, on="event_id", suffixes=("", "_oracle"), how="outer")
    m["rotation"] = m.event_id.map(rotations(s, o))
    m["rotation_legacy"] = m.event_id.map(rotations(legacy_reals[run][0], o))
    m["event_id"] = m.event_id.map(comcat_id)
    pairs.append(m.assign(run=run))
pd.concat(pairs, ignore_index=True).round(6).to_csv(OUT / "oracle_hash_mechanisms.csv", index=False)


# --- 4. The page's numbers from each side (scripts/11, 20, 21 and 23) ------------------------------------------
def frohlich(p_pl, t_pl):
    """Frohlich (1992) class from the P and T plunges (degrees), as scripts/21_faulting_style.py."""
    b_pl = np.degrees(np.arcsin(np.sqrt(np.clip(1 - np.sin(np.radians(p_pl)) ** 2 - np.sin(np.radians(t_pl)) ** 2, 0, 1))))
    return "strike-slip" if b_pl >= 60 else "normal" if p_pl >= 60 else "reverse" if t_pl >= 50 else "oblique"


def axial_mean(az):
    return float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(az))))) / 2 % 180)


def style(r):
    s = pd.Series([frohlich(p, t) for p, t in zip(r.p_plunge, r.t_plunge)], dtype=object).value_counts()
    return dict(n=len(r), styles={k: int(s.get(k, 0)) for k in ("strike-slip", "normal", "reverse", "oblique")},
                p_azimuth_mean=axial_mean(r.p_azimuth), t_azimuth_mean=axial_mean(r.t_azimuth),
                p_plunge_median=float(r.p_plunge.median()), t_plunge_median=float(r.t_plunge.median()))


def numbers(r):
    j = r.assign(comcat_id=r.event_id.map(comcat_id)).merge(scsn, on="comcat_id", suffixes=("", "_s"))
    k = pd.Series([source.kagan_angle(x.strike, x.dip, x.rake, x.strike_s, x.dip_s, x.rake_s) for x in j.itertuples()])
    return dict(mechanisms=len(r), grades={g: int((r.grade == g).sum()) for g in "ABCD"}, matched=len(j),
                kagan_median=float(k.median()), frac_kagan_lt_30=float((k < 30).mean()),
                kagan_by_grade=k.groupby(j.grade).median().round(1).to_dict(),
                a_to_c=style(r[r.grade.isin(["A", "B", "C"])]), d=style(r[r.grade == "D"]))


def ranges(all_numbers):
    """The lowest and highest of every number over the realizations."""
    if isinstance(all_numbers[0], dict):
        return {k: ranges([x[k] for x in all_numbers if k in x]) for k in dict.fromkeys(k for x in all_numbers for k in x)}
    return [min(all_numbers), max(all_numbers)]


page = {}
for run in CATALOGS:
    for side, reals in (("seis, as run", seis_reals[run]), ("seis, hash.legacy", legacy_reals[run]),
                        ("hash_seis", oracle_reals[run])):
        each = [numbers(r) for r in reals]
        page.setdefault(run, {})[side] = dict(first=each[0], range=ranges(each))
    kept, mine = json.loads((OUT / f"hash_{LABELS[run]}.json").read_text()), page[run]["seis, as run"]["first"]
    assert mine["mechanisms"] == kept["n_mechanisms"] and mine["matched"] == kept["n_matched_scsn"], run
    assert {k: v for k, v in mine["grades"].items() if v} == kept["quality"], run
    assert np.isclose(mine["kagan_median"], kept["kagan_median"], rtol=0, atol=1e-9), run
    assert mine["kagan_by_grade"] == kept["kagan_by_quality"], run
faulting = json.loads((OUT / "faulting_style.json").read_text())
for run, part, kept in (("growclust", "a_to_c", "hash_growclust_A-C"), ("growclust", "d", "hash_growclust_D"),
                        ("hypoinverse", "a_to_c", "hash_hypoinverse_A-C")):
    mine = page[run]["seis, as run"]["first"][part]
    assert mine["styles"] == faulting[kept]["styles"] and np.isclose(mine["p_azimuth_mean"], faulting[kept]["p_azimuth_mean"]), kept


def verdict(run):
    """Within the Monte-Carlo limits and the one-trial limits, as run or with HASH v1.2's bugs restored. The limit on
    the gaps stays missed where one differs; with the bugs restored it counts as explained if the original's steps
    give its whole degrees in single precision (it cuts the gaps to whole degrees: PORTING.md, deviation 3)."""
    def explained(side, k):
        got, of = one_trial[side][run]["gaps of the original that its steps give in single precision, of those that differ in the file"]
        return side == LEGACY and k.startswith("same azimuthal gaps") and got == of

    ok = {side: mc_limits[side][run]["all met"] and all(
        v["met"] or explained(side, k) for k, v in one_trial[side][run].items() if isinstance(v, dict)) for side in (AS_RUN, LEGACY)}
    if ok[AS_RUN]:
        return "agrees within random variation"
    return "differs: documented deviation" if ok[LEGACY] else "differs: not explained"


verdicts = {f"hash_{run}": verdict(run) for run in CATALOGS}
order = ["agrees within random variation", "differs: documented deviation", "differs: not explained"]
verdicts["hash"] = max(verdicts.values(), key=order.index)
# what is missed with HASH v1.2's bugs restored
verdicts["missed_by_hash.legacy"] = {run: [k for part in (mc_limits, one_trial) for k, v in part[LEGACY][run].items()
                                          if isinstance(v, dict) and not v["met"]] for run in CATALOGS}
report = dict(
    oracle="hash_seis: seis's driver around HASH v1.2's subroutines (vendor/hash), built by seis's "
           "scripts/build_reference.sh, run by seis.test.reference.hash.focal_mechanisms",
    source="seis's PORTING.md for HASH, 'Differential tests and tolerances': the one-trial limits of "
           "tests/oracle_tests/test_hash.py and the Monte-Carlo limits of diff_mc.rs",
    settings=KW, monte_carlo=mc_limits, one_trial=one_trial,
    realizations=dict(count=REALIZATIONS, oracle_event_shifts=SHIFTS, seis_seeds=list(range(REALIZATIONS))),
    page=page, verdicts=verdicts)
(OUT / "oracle_hash.json").write_text(json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(strict({k: report[k] for k in ("monte_carlo", "one_trial", "page", "verdicts")}), indent=1))
