# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the stresses: pySATSI 0.2.6 on the mechanisms of the first draw.

- The bootstrap of each volume. The programs draw other random numbers, so pySATSI is compared with
  the spread of seis over `SEEDS` seeds.
- The damped inversion of both volumes, with the damping that seis chose: by pySATSI as it is, and by a
  pySATSI with seis's measure of the difference between neighbours, whose solver runs to the end
  (deviations 14 and 15 of seis's PORTING.md for SATSI). Only the second is held against a limit.
  Both are without bootstrap samples, so they check the solution for the mechanisms as given; the
  study's own stresses are means over samples.

Writes results/oracle_satsi.csv, oracle_field.csv and their parts of oracle_tolerances.json.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import pysatsi  # noqa: E402
import seis.source.satsi as satsi  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402
from oracles import DRAW, RESULTS, study_mechanisms, tolerances, write  # noqa: E402

KEYS = ["strike", "dip", "rake"]
SEEDS, SAMPLES = 20, 1000  # the samples are seis's default
events, located = truth.events(DRAW), truth.located(DRAW, truth.events(DRAW))
study, study_tensors = study_mechanisms(), study_mechanisms("tensors")
study_stress = pd.read_csv(RESULTS / "stress.csv").query("draw == @DRAW and grades == 'all'")

side = located.set_index("event").x.lt(0).map({True: "west", False: "east"})
sources = {("truth", 0): events}
for (way, stations), g in pd.concat([study, study_tensors]).groupby(["way", "stations"], sort=False):
    sources[way, stations] = g
jobs, ours, spreads = [], [], []
NAMES = {"s1_uncertainty": "s1", "shmax_uncertainty": "shmax", "phi": "phi", "phi_uncertainty": "phi_stated"}
for (source, stations), m in sources.items():
    for volume in case.VOLUMES.volume:
        own = m[m.event.map(side) == volume]
        planes = {k: own[k].to_numpy(float) for k in KEYS}
        if len(planes["strike"]) < 3:
            continue
        for way, options in user.STRESS_WAYS.items():
            runs = [user.stress(own, **options, n_bootstrap=SAMPLES, seed=s) for s in range(SEEDS)]
            if runs[0] is None:  # these mechanisms determine no stress
                continue
            mine = study_stress[(study_stress.source == source) & (study_stress.stations == stations) & (study_stress.volume == volume) & (study_stress.way == way)].iloc[0]
            for name in ("s1_azimuth", "s1_uncertainty", "shmax_azimuth", "shmax_uncertainty", "phi", "phi_uncertainty"):  # the study's results
                assert np.isclose(float(runs[0][name]), mine[name], rtol=1e-4), (source, stations, volume, way, name)
            ours.append((dict(source=source, stations=stations, volume=volume, way=way, mechanisms=len(planes["strike"])), runs))
            # pySATSI counts the mechanisms as given among its samples, and gives the stress before its last update
            jobs.append(planes | dict(nboot=SAMPLES + 1, niterations=11 if options.get("choose_planes") else 0))
rows = []
for (label, runs), their in zip(ours, pysatsi.run(jobs)):
    samples = {k.removeprefix("samples_"): v for k, v in their.items() if k.startswith("samples_")}
    axes = angles.directions(samples["az1"], samples["pl1"])
    middle = np.linalg.eigh(axes.T @ axes)[1][:, -1]
    rank = int((len(axes) - 1) * 0.05)
    stated = np.sort(angles.between(axes, middle))[::-1][rank]
    one = runs[0]
    seeds = {k: np.array([float(r[k]) for r in runs]) for k in NAMES}
    turn = angles.turned([float(r["shmax_azimuth"]) for r in runs], float(one["shmax_azimuth"]))
    centre = float(one["shmax_azimuth"]) + turn.mean()

    def deviations(value, name):
        return abs(value - seeds[name].mean()) / seeds[name].std()

    rows.append(label | dict(
        s1_apart=float(angles.between(angles.directions(one["s1_azimuth"], one["s1_plunge"]), middle)),
        s1_stated=float(one["s1_uncertainty"]), s1_stated_pysatsi=stated, s1_stated_deviations=deviations(stated, "s1_uncertainty"),
        shmax=float(one["shmax_azimuth"]), shmax_pysatsi=float(their["mean_shmax"][0]) % 180,
        shmax_deviations=abs(float(angles.turned(their["mean_shmax"][0], centre))) / turn.std(),
        phi=float(one["phi"]), phi_pysatsi=samples["phi"].mean(), phi_deviations=deviations(samples["phi"].mean(), "phi"),
        phi_stated=float(one["phi_uncertainty"]), phi_stated_pysatsi=float(their["mean_uncert_phi"][0])))
stress = pd.DataFrame(rows)
write(stress, "oracle_satsi")

damped = study_stress[study_stress.way == "field"]
jobs, labels = [], []
for (source, stations), m in sources.items():
    chosen = damped[(damped.source == source) & (damped.stations == stations)].damping.iloc[0]
    volume = m.event.map(side)
    if not chosen > 0 or volume.nunique() < 2:
        continue
    again, damping = user.stress_field(m, volume)  # the study's results
    assert np.isclose(damping, chosen, rtol=1e-4), (source, stations)
    for v, stress_of in again.items():
        mine = damped[(damped.source == source) & (damped.stations == stations) & (damped.volume == v)].iloc[0]
        for name in ("s1_azimuth", "shmax_azimuth", "shmax_uncertainty", "phi", "phi_uncertainty"):
            assert np.isclose(float(stress_of[name]), mine[name], rtol=1e-4), (source, stations, v, name)
    table = pd.DataFrame(dict(event_id=m.event, strike_1=m.strike, dip_1=m.dip, rake_1=m.rake))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = satsi.stress_field(dict(focal_mechanisms=table), groups=dict(zip(m.event, volume)), neighbors=[("west", "east")],
                                 damping=chosen, n_bootstrap=0)[0].set_index("group").loc[["west", "east"]]
    labels.append((dict(source=source, stations=stations, damping=chosen), out.filter(like="tensor_").to_numpy()))
    # its damping enters by the fourth power
    jobs.append({k: m[k].to_numpy(float) for k in KEYS} | dict(cell=(volume == "east").astype(int).to_numpy(), pairs=[(0, 1)], damp_param=chosen**0.25))
rows = []
for (label, tensors), their in zip(labels, pysatsi.run(jobs)):
    row = dict(label)
    for name in ("frobenius", "own"):
        xx, xy, xz, yy, yz, zz = their[name][:2].T  # its x is east, y north and z up
        row[f"{name}_tensor_apart"] = np.abs(tensors - np.stack([zz, yy, xx, -yz, xz, -xy], axis=1)).max()
    rows.append(row)
field = pd.DataFrame(rows)
write(field, "oracle_field")


deviations = stress[["s1_stated_deviations", "shmax_deviations", "phi_deviations"]].max().max()
tolerances({
    "satsi_deviations": dict(allowed=4.0, why="standard deviations of seis over the seeds, as in seis's oracle test: the direction of compression, phi and the stated range of S1",
                             seeds=SEEDS,
                             seen=float(f"{deviations:.3g}"), within=bool(deviations <= 4)),
    "field_tensor": dict(allowed=1e-6, why="of S1 - S3, by a pySATSI with seis's measure of the difference between neighbours, solved to the end",
                         seen=float(f"{field.frobenius_tensor_apart.max():.3g}"), within=bool(field.frobenius_tensor_apart.max() <= 1e-6)),
    "field_tensor_own_measure": dict(allowed=None, why="pySATSI as it is: another measure of the difference (deviation 14), so no limit was set",
                                     seen=float(f"{field.own_tensor_apart.max():.3g}"), within=None)})
