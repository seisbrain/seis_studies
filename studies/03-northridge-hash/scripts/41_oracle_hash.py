# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: the original HASH v1.2 on the inputs seis received, compared with seis.

Two builds of the original run here, both from HASH v1.2's unmodified subroutines:

- hash_driver1 to hash_driver3, HASH's own sample drivers (scripts/40_build_hash_drivers.sh),
  reading the example files themselves;
- hash_seis, the driver seis's oracle tests use (seis.test.reference.hash, from SEIS_BIN_DIR,
  built by seis's scripts/build_reference.sh), given the same catalog, stations, models and
  S/P ratios that scripts/01_mechanisms.py gave seis.

Run 1 (measured rays) goes to hash_driver1, which reads the same rays seis was given; the
modelled-ray runs go to hash_seis. Each is run at the study's settings, with one trial (no
random numbers) to compare the deterministic part, and in eight random realizations of each
side (the original's single random stream moved on by reordering the events, seis's seeds 0
to 7) to compare the Monte-Carlo noise. The drivers' own runs of examples 2 and 3 on the
files are compared too.
"""

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from obspy.imaging.beachball import aux_plane
import seis.io as sio
import seis.source.hash as hash
from seis import source
from seis.core.tables import EventTables
from seis.source.hash import DEFAULTS
from seis.source.hash._catalog import collect
from seis.test.reference._programs import run_program
from seis.test.reference.hash import focal_mechanisms as original
from seis.test.reference.hash.core import _velocity_file, read_output, write_input

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
BUILD = STUDY / "build" / "hash"
root = DATA / "hash"
REALIZATIONS = 8
RUNS = ("1", "2", "3", "3_open", "2_all", "3_all")
if not os.environ.get("SEIS_BIN_DIR"):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hash_seis): seis's scripts/build_reference.sh")
for n in (1, 2, 3):
    if not (BUILD / f"hash_driver{n}").exists():
        raise SystemExit("build the HASH drivers first: scripts/40_build_hash_drivers.sh")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item()) + "\n")


# --- The inputs, decoded exactly as scripts/01_mechanisms.py decodes them -------------------
controls = [(root / f"example{i}.inp").read_text().splitlines() for i in (1, 2, 3)]
models_all = [s for s in controls[1] if s.startswith("vz.")]
story_models = ["vz.socal"]
options = dict(n_trials=30, grid_spacing=5, max_mechanisms=500, bad_fraction=.1,
               cutoff_angle=45, min_multiple_probability=.25, legacy_hash_v12=True)
rev = hash.io.read_reversals(root / "scsn.reverse")
events1, raw = hash.io.read_fpfit_phase(root / "north1.phase")
p = hash.io.apply_reversals(raw, events1, rev)
p = p[p.polarity.isin(["positive", "negative"]) & (p.weight <= 1)]
counts = p.groupby("event_id", sort=False).size().reindex(events1.event_id)
events, raw = hash.io.read_scedc_phase(root / "north2.phase")
fixed = hash.io.apply_reversals(raw, events, rev)
cat = sio.read_events(root / "north2.phase")
cat.picks["polarity"] = cat.picks.resource_id.map(fixed.set_index("resource_id").polarity)
stations = hash.io.read_stations(root / "scsn.stations")
amp = hash.io.read_amplitudes(root / "north3.amp")
cor = hash.io.read_corrections(root / "north3.statcor")
amp["observed_channel"] = amp.channel
alias = amp.station.isin(["NHL", "GRH", "SMF", "SYL"]) & amp.channel.str.startswith("E")
amp.loc[alias, "channel"] = "V" + amp.loc[alias, "channel"].str[1:]
a = amp[amp.event_id.isin(events.event_id)].merge(cor.drop(columns="network"), on=["station", "channel"], validate="m:1")
a = a[(a.p_amplitude.abs() >= 3 * a.p_noise) & (a.s_amplitude >= 3 * a.s_noise) & (a.p_amplitude != 0)].copy()
a["sp_ratio"] = a.s_amplitude / a.p_amplitude.abs() * 10 ** (-a.correction)
models = {f: sio.read_velocity_model(root / f, vp_vs=1.73) for f in models_all}


def catalog_kwargs(run):
    """The keywords scripts/01_mechanisms.py gives focal_mechanisms for `run`."""
    kwargs = dict(max_distance=120000)
    if run[0] == "3":
        kwargs = dict(sp_ratios=a, min_observations=0, sp_noise=.3, max_distance=1000000)
    if run == "3_open":
        kwargs.update(max_azimuthal_gap=360, max_takeoff_gap=180)
    use = models_all if run.endswith("_all") else story_models
    return [models[f] for f in use], kwargs


def preferred(rows):
    """One row per event: its most probable solution (as the study picks them)."""
    df = pd.DataFrame(rows)
    return df.sort_values("probability", ascending=False, kind="stable").drop_duplicates("event_id")


def from_catalog(result):
    fm = result.focal_mechanisms
    fm = fm[fm.preferred]
    rows = []
    for f in fm.itertuples():
        comment = str(f.comments)
        match = re.search(r"S/P ratios (\d+)", comment)
        rows.append(dict(event_id=f.event_id, grade=f.quality, n=f.station_polarity_count,
                         ratios=int(match[1]) if match else 0, misfit=f.misfit,
                         probability=f.probability, strike=f.strike_1, dip=f.dip_1, rake=f.rake_1))
    return preferred(rows)


def seis_run(run, n_trials=30, seed=0):
    """seis's preferred mechanisms of `run`, as scripts/01_mechanisms.py runs them."""
    opts = dict(options, n_trials=n_trials, seed=seed)
    if run == "1":
        r = hash.focal_mechanisms_arrays(
            p.azimuth.to_numpy() % 360, p.epicentral_distance.to_numpy(),
            p.polarity.map({"positive": 1, "negative": -1}).to_numpy(int), p.onset.eq("impulsive").to_numpy(),
            np.r_[0, counts.cumsum()], takeoff=p.takeoff.to_numpy(),
            azimuth_sigma=p.azimuth_uncertainty.fillna(0).to_numpy(),
            takeoff_sigma=p.takeoff_uncertainty.fillna(0).to_numpy(),
            event_id=events1.event_id.to_numpy(), max_output=300, max_distance=120000, **opts)
        return preferred([dict(event_id=events1.event_id.iloc[i], grade=str(r["solution_quality"][j]),
                               n=r["n_polarities"][i], ratios=0, misfit=r["misfit_fraction"][j],
                               **{k: r[k][j] for k in ("strike", "dip", "rake", "probability")})
                          for j, i in enumerate(r["solution_event"])])
    use, kwargs = catalog_kwargs(run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(hash.focal_mechanisms(cat, stations, use, **opts, **kwargs))


def reordered(order):
    """The catalog with its events in `order` (positions); every table else unchanged."""
    tables = cat.as_dict()
    tables["events"] = tables["events"].iloc[order].reset_index(drop=True)
    return EventTables(**tables)


def oracle_catalog(run, n_trials=30, shift=0):
    """hash_seis on the catalog inputs seis received, events cyclically shifted by `shift`."""
    use, kwargs = catalog_kwargs(run)
    opts = {k: v for k, v in options.items() if k not in ("max_mechanisms", "legacy_hash_v12")}
    order = np.roll(np.arange(len(cat.events)), -shift)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_catalog(original(reordered(order), stations, use, **dict(opts, n_trials=n_trials), **kwargs))


def blocks(path):
    """The event blocks of a phase file (header, picks, terminator)."""
    out, cur = [], []
    for line in Path(path).read_text().splitlines(keepends=True):
        cur.append(line)
        if line[:4].strip() == "" and len(cur) > 1:
            out.append(cur)
            cur = []
    assert not "".join(cur).strip()
    return out


def driver(n, control, phase=None, shift=0, bindir=BUILD):
    """Run hash_driver<n> with the control lines in a fresh folder holding the example files;
    with `shift`, the phase file's events are cyclically shifted (the random stream moves on)."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in root.iterdir():
            if f.is_file():
                shutil.copy(f, tmp)
        if shift:
            b = blocks(root / phase)
            Path(tmp, phase).write_text("".join("".join(x) for x in b[shift:] + b[:shift]))
        proc = subprocess.run([str(bindir / f"hash_driver{n}")], input="\n".join(control) + "\n",
                              cwd=tmp, capture_output=True, text=True, timeout=600)
        if proc.returncode:
            raise RuntimeError(f"hash_driver{n} failed: {proc.stderr[-500:]}")
        out = control[{1: 2, 2: 3, 3: 5}[n]]
        return read_out(Path(tmp, out).read_text(), n == 3)


def read_out(text, sp):
    """A sample driver's mechanism file (the format of example1.out to example3.out)."""
    rows = []
    for line in text.splitlines():
        x = line.split()
        rows.append(dict(event_id=x[0], strike=float(x[21]), dip=float(x[22]), rake=float(x[23]),
                         n=int(x[26]), misfit=int(x[27]) / 100, grade=x[28], probability=int(x[29]) / 100,
                         ratios=int(x[31]) if sp else 0, multiple=line.rstrip().endswith("*")))
    return rows


def control(n, models=None, n_trials=None):
    """Example n's control lines, with another model list or number of trials."""
    c = [s for s in controls[n - 1] if s.strip()]
    if n_trials is not None:
        c[{1: 8, 2: 9, 3: 8}[n]] = str(n_trials)  # the line of nmc
    if models is not None:
        k = next(i for i, s in enumerate(c) if s.startswith("vz.")) - 1  # the number of models
        c = c[:k] + [str(len(models))] + list(models)
    return c


def oracle(run, n_trials=30, shift=0):
    """The oracle of `run`: hash_driver1 for the measured rays, hash_seis otherwise."""
    if run == "1":
        return preferred(driver(1, control(1, n_trials=n_trials), "north1.phase", shift))
    return oracle_catalog(run, n_trials, shift)


def rotations(x, y):
    """Kagan angle between the preferred mechanisms of x and y, by event (Series)."""
    m = x.merge(y, on="event_id", suffixes=("_x", "_y"))
    return pd.Series([source.kagan_angle(r.strike_x, r.dip_x, r.rake_x, r.strike_y, r.dip_y, r.rake_y)
                      for r in m.itertuples()], index=m.event_id)


def bundled(run):
    """The original's bundled output example<n>.out, preferred solutions."""
    return preferred(read_out((root / f"example{run[0]}.out").read_text(), run[0] == "3"))


def joined(x, y, prefix):
    keep = ["event_id", "strike", "dip", "rake", "grade", "n", "ratios", "misfit", "probability"]
    return x[keep].merge(y[keep], on="event_id", how="outer", suffixes=("", "_" + prefix))


# --- 1. seis as run: the copy of the decoding reproduces results/example<run>.csv -------------
as_run = {}
for run in RUNS:
    s = seis_run(run)
    study = pd.read_csv(OUT / f"example{run}.csv", dtype={"event_id": str})
    study = study[~study.secondary]
    m = study.merge(s, on="event_id", suffixes=("", "_now"))
    assert len(m) == 24 and len(s) == 24, run
    for k in ("strike", "dip", "rake", "misfit", "probability"):
        assert np.allclose(m[k], m[k + "_now"], rtol=0, atol=1e-9), (run, k)
    assert (m.grade == m.grade_now).all() and (m.n == m.n_now).all() and (m.ratios == m.ratios_now).all(), run
    as_run[run] = s

# --- 2. The oracle at the study's settings ----------------------------------------------------
summary, per_event = [], {}
for run in RUNS:
    o, s, ref = oracle(run), as_run[run], bundled(run)
    df = joined(s, o, "oracle")
    df["seis_oracle"] = df.event_id.map(rotations(s, o))
    df["oracle_original"] = df.event_id.map(rotations(o, ref))
    df["seis_original"] = df.event_id.map(rotations(s, ref))
    df.to_csv(OUT / f"oracle_example{run}.csv", index=False)
    per_event[run] = df
    med, tail = (10, 25) if run == "1" else (15, 35)
    summary.append(dict(
        run=run, program="hash_driver1" if run == "1" else "hash_seis", solutions=len(o),
        polarities=o.n.sum(), ratios=o.ratios.sum(), median_misfit=o.misfit.median(),
        **{g: o.grade.eq(g).sum() for g in "ABCD"},
        median_rotation_original=df.oracle_original.median(), largest_rotation_original=df.oracle_original.max(),
        within_tail_original=df.oracle_original.le(tail).sum(), tail=tail,
        same_polarity_counts=(df.n == df.n_oracle).sum(), same_ratio_counts=(df.ratios == df.ratios_oracle).sum(),
        same_grades=(df.grade == df.grade_oracle).sum(),
        median_rotation_seis=df.seis_oracle.median(), largest_rotation_seis=df.seis_oracle.max(),
        largest_misfit_difference=(df.misfit - df.misfit_oracle).abs().max(),
        largest_probability_difference=(df.probability - df.probability_oracle).abs().max()))
pd.DataFrame(summary).to_csv(OUT / "oracle_summary.csv", index=False)

# --- 3. One trial: nothing random (2_all and 3_all use only their first model: as 2 and 3) ----
single, single_oracle = [], {}
for run in ("1", "2", "3"):
    s, o = seis_run(run, n_trials=1), oracle(run, n_trials=1)
    single_oracle[run] = o
    df = joined(s, o, "oracle")
    df["rotation"] = df.event_id.map(rotations(s, o))
    df.insert(0, "run", run)
    single.append(df)
single = pd.concat(single)
single.to_csv(OUT / "oracle_single_trial.csv", index=False)
angles = ["strike", "dip", "rake"]


def printed_alike(g):
    """seis's mechanism, rounded to whole degrees on either nodal plane, as the oracle printed it."""
    printed = g[[a + "_oracle" for a in angles]].to_numpy()
    planes = g[angles].to_numpy()
    aux = np.array([aux_plane(*p) for p in planes])
    return ((planes.round() == printed).all(1) | (aux.round() == printed).all(1)).sum()


pd.DataFrame([dict(
    run=run, events=len(g), same_polarity_counts=(g.n == g.n_oracle).sum(),
    same_ratio_counts=(g.ratios == g.ratios_oracle).sum(), same_grades=(g.grade == g.grade_oracle).sum(),
    # hash_driver1 prints whole degrees: seis's angles rounded the same way, as printed
    printed_identical=printed_alike(g) if run == "1" else np.nan,
    median_rotation=g.rotation.median(), largest_rotation=g.rotation.max(),
    above_0_1=(g.rotation > .1).sum(), above_1=(g.rotation > 1).sum(),
    largest_probability_difference=(g.probability - g.probability_oracle).abs().max(),
    largest_misfit_difference=(g.misfit - g.misfit_oracle).abs().max())
    for run, g in single.groupby("run", sort=False)]).to_csv(OUT / "oracle_single_trial_summary.csv", index=False)

# --- 4. Monte-Carlo noise: eight realizations of each program --------------------------------
noise, grades = [], []
for run in RUNS:
    if run == "3_open":
        continue  # identical to 3 on both sides (no event has a gap beyond the limits)
    shifts = [0] + [3 * k for k in range(1, REALIZATIONS)]
    o = [oracle(run, shift=k) for k in shifts]
    s = [as_run[run]] + [seis_run(run, seed=k) for k in range(1, REALIZATIONS)]
    pairs = {"oracle-oracle": [(o[0], o[k]) for k in range(1, REALIZATIONS)],
             "seis-seis": [(s[0], s[k]) for k in range(1, REALIZATIONS)],
             "seis-oracle": [(s[k], o[k]) for k in range(REALIZATIONS)]}
    for kind, pp in pairs.items():
        rot = pd.concat([rotations(x, y) for x, y in pp])
        gdiff = [int((x.merge(y, on="event_id").pipe(lambda m: m.grade_x != m.grade_y)).sum()) for x, y in pp]
        pdiff = pd.concat([x.merge(y, on="event_id").pipe(lambda m: (m.probability_x - m.probability_y).abs())
                           for x, y in pp])
        noise.append(dict(run=run, pair=kind, pairs=len(pp), events=len(rot), median_rotation=rot.median(),
                          p90_rotation=rot.quantile(.9), largest_rotation=rot.max(),
                          grade_disagreements_mean=np.mean(gdiff), probability_difference_mean=pdiff.mean()))
    for side, rs in (("oracle", o), ("seis", s)):
        for k, r in enumerate(rs):
            grades.append(dict(run=run, program=side, realization=k, **{g: r.grade.eq(g).sum() for g in "ABCD"},
                               median_misfit=r.misfit.median(), mean_probability=r.probability.mean()))
pd.DataFrame(noise).to_csv(OUT / "oracle_noise.csv", index=False)
pd.DataFrame(grades).to_csv(OUT / "oracle_grades.csv", index=False)

# --- 5. The sample drivers on the files: the original's own reading of examples 2 and 3 -------
drivers = []
runs = {"1": (1, None), "2": (2, story_models), "2_all": (2, None), "3": (3, story_models), "3_all": (3, None)}
every = []
for run, (n, use) in runs.items():
    every += [dict(run=run, **r) for r in driver(n, control(n, models=use))]
    d = preferred([r for r in every if r["run"] == run])
    ref, o, s = bundled(run), per_event[run], as_run[run]
    o = o[["event_id"] + [c for c in o.columns if c.endswith("_oracle")]]
    o = o.rename(columns=lambda c: c.removesuffix("_oracle"))
    for label, other in (("bundled output", ref), ("oracle", o), ("seis", s)):
        m = d.merge(other, on="event_id", suffixes=("", "_other"))
        rot = rotations(d, other)
        drivers.append(dict(run=run, driver=f"hash_driver{n}", compared_with=label, events=len(m),
                            identical=int(((m[["strike", "dip", "rake"]].to_numpy()
                                            == m[["strike_other", "dip_other", "rake_other"]].round().to_numpy()).all(1)
                                           & (m.grade == m.grade_other)).sum()),
                            same_polarity_counts=int((m.n == m.n_other).sum()),
                            same_ratio_counts=int((m.ratios == m.ratios_other).sum()),
                            same_grades=int((m.grade == m.grade_other).sum()),
                            median_rotation=rot.median(), largest_rotation=rot.max()))
# The drivers' own reading of the files, with nothing random: one trial against hash_seis
driver_single = {}
for run in ("2", "3"):
    n, use = runs[run]
    d = preferred(driver(n, control(n, models=use, n_trials=1)))
    m = d.merge(single_oracle[run], on="event_id", suffixes=("", "_other"))
    rot = driver_single[run] = rotations(d, single_oracle[run])
    drivers.append(dict(run=run, driver=f"hash_driver{n}, one trial", compared_with="oracle, one trial",
                        events=len(m), identical=np.nan, same_polarity_counts=int((m.n == m.n_other).sum()),
                        same_ratio_counts=int((m.ratios == m.ratios_other).sum()),
                        same_grades=int((m.grade == m.grade_other).sum()),
                        median_rotation=rot.median(), largest_rotation=rot.max()))
pd.DataFrame(drivers).to_csv(OUT / "oracle_drivers.csv", index=False)
pd.DataFrame(every).to_csv(OUT / "oracle_driver_solutions.csv", index=False)  # multiples included

# --- 6. The arithmetic alone: the drivers built with -O0 against the -O3 oracle ---------------
compiler = []
for run, (n, use) in runs.items():
    x = preferred(driver(n, control(n, models=use)))
    y = preferred(driver(n, control(n, models=use), bindir=BUILD / "O0"))
    m = x.merge(y, on="event_id")
    rot = rotations(x, y)
    compiler.append(dict(run=run, driver=f"hash_driver{n}", events=len(m),
                         identical=int(((m[["strike_x", "dip_x", "rake_x"]].to_numpy()
                                         == m[["strike_y", "dip_y", "rake_y"]].to_numpy()).all(1)
                                        & (m.grade_x == m.grade_y)).sum()),
                         same_grades=int((m.grade_x == m.grade_y).sum()),
                         median_rotation=rot.median(), largest_rotation=rot.max()))
pd.DataFrame(compiler).to_csv(OUT / "oracle_compiler.csv", index=False)
save("oracle_inputs", dict(realizations=REALIZATIONS, shifts=[0] + [3 * k for k in range(1, REALIZATIONS)],
                           seeds=list(range(REALIZATIONS)), compiler=(BUILD / "compiler.txt").read_text().strip(),
                           drivers={"1": "hash_driver1", "modelled rays": "hash_seis"}))

# --- 7. One trial, inside the search: the rays and acceptable mechanisms of both programs -----
# hash_seis is run as seis.test.reference.hash runs it (its _run, written out here to keep the
# acceptable planes and first-trial rays it prints), on the same collected observations.
def tensors(planes):
    """Unit double-couple moment tensors (6 components) of planes: the same for either nodal plane."""
    s, d, r = (np.radians(planes[k].to_numpy(float))[:, None] for k in ("strike", "dip", "rake"))
    n = np.hstack([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])  # north, east, down
    u = np.hstack([np.cos(r) * np.cos(s) + np.sin(r) * np.cos(d) * np.sin(s),
                   np.cos(r) * np.sin(s) - np.sin(r) * np.cos(d) * np.cos(s), -np.sin(r) * np.sin(d)])
    m = n[:, :, None] * u[:, None, :] + u[:, :, None] * n[:, None, :]
    return m[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


inside = []
for run in ("2", "3"):
    use, kwargs = catalog_kwargs(run)
    sp = kwargs.get("sp_ratios")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = collect(cat, stations, True, sp_ratios=sp, takeoff_uncertainty=DEFAULTS["takeoff_uncertainty"],
                         bottom=100000.0)
        arrays = hash.focal_mechanism_inputs(cat, stations, use, sp_ratios=sp, max_distance=kwargs["max_distance"])
    mine = hash.focal_mechanisms_arrays(**arrays, **dict(options, n_trials=1), max_output=500,
                                        max_distance=kwargs["max_distance"],
                                        min_observations=kwargs.get("min_observations", 8))
    with tempfile.TemporaryDirectory() as wd:
        write_input(Path(wd, "hash.inp"), inputs, azimuth_uncertainty=DEFAULTS["azimuth_uncertainty"],
                    depth_uncertainty=DEFAULTS["depth_uncertainty"])
        _velocity_file(Path(wd, "vz1.txt"), use[0])
        control = (f"{kwargs.get('min_observations', 8)} 90 60 5.0 1 500 0.1 {kwargs['max_distance'] / 1000} "
                   f"45 0.25")
        run_program("hash_seis", cwd=wd, stdin="\n".join(
            ["hash.inp", "hash.out", control, f"{int(sp is not None)} 0.3", "1", "1", "vz1.txt"]) + "\n")
        mechs, planes, obs = read_output(Path(wd, "hash.out"))
    ids = inputs.events.event_id.to_numpy()
    assert list(ids) == list(arrays["event_id"])
    acc = pd.DataFrame({k: mine[f"acceptable_{k}"] for k in ("event", "strike", "dip", "rake")})
    used = pd.DataFrame(dict(event=mine["used_event"], azimuth=mine["used_azimuth"],
                             takeoff=180 - mine["used_takeoff"]))  # HASH measures from the upward vertical
    single_run = single[single.run == run].set_index("event_id")
    for k, event_id in enumerate(ids):
        sa = tensors(acc[acc.event == k])
        sb = tensors(planes[planes.event_index == k])
        common = int((np.abs(sa[:, None, :] - sb[None, :, :]).max(-1).min(1) < 0.01).sum())
        u, o = used[used.event == k], obs[obs.event_index == k]
        assert len(u) == len(o) and np.allclose(np.sort(u.azimuth % 360), np.sort(o.azimuth), atol=1e-3)
        ta = u.sort_values("azimuth").takeoff.to_numpy()
        tb = o.sort_values("azimuth").takeoff_hash.to_numpy()
        inside.append(dict(run=run, event_id=event_id, n_acceptable=mine["n_acceptable"][k],
                           sampled=mine["n_acceptable"][k] > 500, acceptable=len(sa), acceptable_oracle=len(sb),
                           common=common, identical_set=common == len(sa) == len(sb),
                           largest_takeoff_difference=np.abs(ta - tb).max(),
                           rotation=single_run.loc[event_id, "rotation"],
                           driver_rotation=driver_single[run].loc[event_id]))
inside = pd.DataFrame(inside)
inside.to_csv(OUT / "oracle_single_trial_sets.csv", index=False)
